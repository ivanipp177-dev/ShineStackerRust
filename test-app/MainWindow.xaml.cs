using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace ShineStackerRust.TestApp;

/// <summary>
/// .NET test stand for the Rust DLL, shaped like the working program:
/// the stack is preloaded into byte arrays, pinned for the call
/// duration, and processed by ssr_stack (P/Invoke) on a background
/// thread with progress/cancellation exactly as the host app does.
/// </summary>
public partial class MainWindow : Window
{
    private readonly List<byte[]> _frameBytes = new();
    private int _width;
    private int _height;
    private int _bpp;
    private uint _formatCode;
    private bool _dllOk;
    private NativeSession? _activeSession;
    private double _progressLo;
    private double _progressHi = 100.0;
    private string _progressLabel = "";

    public MainWindow()
    {
        InitializeComponent();
        Loaded += OnLoaded;
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        BenchLogText.Clear();
        try
        {
            uint v = Native.ssr_version();
            DllVersionText.Text = $"DLL {(v >> 16) & 0xFF}.{(v >> 8) & 0xFF}.{v & 0xFF}";
            _dllOk = true;
            SetStatus("Готово: выберите папку со стеком.");
        }
        catch (Exception ex)
        {
            DllVersionText.Text = "DLL не загружена";
            string searched = string.Join("; ", Native.CandidatePaths().Take(3));
            SetStatus(
                $"Не удалось загрузить shine_stacker_rust.dll: {ex.Message} " +
                $"Искали: {searched}. Соберите библиотеку (cargo build --release) " +
                "и положите DLL рядом с exe; если файл на месте — установите " +
                "Microsoft Visual C++ Redistributable 2015-2022 (x64).",
                error: true);
        }
        RefreshButtons(busy: false);
    }

    private void SelectFolder_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog
        {
            Title = "Папка со стеком (stack.json + raw-кадры)",
            Multiselect = false,
        };
        if (dialog.ShowDialog() != true)
            return;

        string folder = dialog.FolderName;
        FolderPathText.Text = folder;
        try
        {
            LoadStack(folder);
            if (_dllOk)
            {
                SetStatus(
                    $"Загружено кадров: {_frameBytes.Count}. " +
                    "Нажмите «Запустить стекинг» или «Тест: сравнение алгоритмов».");
            }
            else
            {
                SetStatus(
                    $"Кадров загружено: {_frameBytes.Count}. Но DLL не загружена — " +
                    "стекинг недоступен (см. сообщение о DLL выше).",
                    error: true);
            }
        }
        catch (Exception ex)
        {
            InfoText.Text = "Ошибка загрузки стека.";
            SetStatus(ex.Message, error: true);
        }
        RefreshButtons(busy: false);
    }

    private void LoadStack(string folder)
    {
        ClearLoaded();

        string[] candidates = Directory.GetFiles(folder, "*.json")
            .OrderBy(p => Path.GetFileName(p) == "stack.json" ? 0 : 1)
            .ThenBy(p => p)
            .ToArray();
        if (candidates.Length == 0)
            throw new InvalidOperationException(
                "В папке нет stack.json. Ожидается стек формата samples (Width/Height/Frames).");

        string[] fileNames;
        using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(candidates[0])))
        {
            JsonElement root = doc.RootElement;
            _width = root.GetProperty("Width").GetInt32();
            _height = root.GetProperty("Height").GetInt32();
            string formatText = root.TryGetProperty("Format", out JsonElement f)
                ? f.GetString() ?? "Bgr32"
                : "Bgr32";
            (_formatCode, _bpp) = formatText switch
            {
                "Bgr32" => (2u, 4),
                "Bgr24" => (1u, 3),
                "Gray8" => (0u, 1),
                _ => throw new InvalidOperationException($"Неподдерживаемый формат в stack.json: {formatText}"),
            };
            fileNames = root.GetProperty("Frames").EnumerateArray()
                .Select(fr => fr.GetProperty("FileName").GetString()
                    ?? throw new InvalidOperationException("В Frames нет FileName."))
                .ToArray();
        }

        long expected = (long)_width * _height * _bpp;
        foreach (string name in fileNames)
        {
            string path = Path.Combine(folder, name);
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.LongLength != expected)
                throw new InvalidOperationException(
                    $"{name}: размер {bytes.Length} не равен {_width}x{_height}x{_bpp}={expected}.");
            _frameBytes.Add(bytes);
        }

        long totalMb = _frameBytes.Sum(b => (long)b.Length) / (1024 * 1024);
        InfoText.Text =
            $"Стек: {_width}×{_height}, формат {FormatDisplayName()}, " +
            $"кадров: {_frameBytes.Count}, объём исходников: ~{totalMb} МБ. " +
            "На время стекинга буферы закреплены (pinned), кнопка «Отмена» останавливает работу.";
    }

    private void ClearLoaded()
    {
        _frameBytes.Clear();
        PyramidImage.Source = null;
        DepthImage.Source = null;
        StackProgress.Value = 0;
        BenchLogText.Clear();
    }

    private bool IsDepthSelected => AlgorithmCombo.SelectedIndex == 1;

    private string FormatDisplayName() => _formatCode switch
    {
        2u => "Bgr32",
        1u => "Bgr24",
        0u => "Gray8",
        _ => $"fmt{_formatCode}",
    };

    private async void Stack_Click(object sender, RoutedEventArgs e)
    {
        if (_frameBytes.Count < 2)
        {
            SetStatus("Нужно не меньше двух кадров.", error: true);
            return;
        }

        NativeSession? session = null;
        try
        {
            RefreshButtons(busy: true);
            session = new NativeSession(_frameBytes, _width, _height, _bpp, _formatCode);
            _activeSession = session;

            bool tiled = TiledCheckBox.IsChecked == true;
            uint flags = Native.FlagAlign
                | (IsDepthSelected ? Native.FlagDepthMap : 0u)
                | (tiled ? Native.FlagTiled : 0u);
            string algoName = (IsDepthSelected ? "Depth Map" : "Pyramid halo")
                + (tiled ? " + Тайлы" : "");
            var run = await RunOnceAsync(
                session, _frameBytes.Count, flags, $"Стекинг ({algoName})", 0, 100);

            if (run.Code == 0)
            {
                ShowResult(run.Out, IsDepthSelected ? DepthImage : PyramidImage);
                StackProgress.Value = 100;
                SetStatus(
                    $"Готово за {run.ElapsedSec.ToString("0.0", CultureInfo.InvariantCulture)} с " +
                    $"({algoName}): использовано кадров {run.Stats.FramesUsed}/{run.Stats.FrameCount}, " +
                    $"опорный кадр {run.Stats.ReferenceIndex + 1}; " +
                    $"align {run.Stats.AlignMs} мс, fusion {run.Stats.FusionMs} мс.");
            }
            else if (run.Code == 5)
            {
                SetStatus("Стекинг отменён пользователем.", error: true);
            }
            else
            {
                SetStatus($"Ошибка стекинга (код {run.Code}): {LastError()}", error: true);
            }
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка: {ex.Message}", error: true);
        }
        finally
        {
            _activeSession = null;
            session?.Dispose();
            RefreshButtons(busy: false);
        }
    }

    /// <summary>
    /// Full DLL test: both algorithms on the whole stack, fusion-only
    /// subset timings (slope/collapse estimate), then quality metrics
    /// computed from the two Bgr24 outputs. All native work goes
    /// through ssr_stack exactly like the working program; timings
    /// come from SsrStats plus wall clock around each call.
    /// </summary>
    private async void Bench_Click(object sender, RoutedEventArgs e)
    {
        if (_frameBytes.Count < 2)
        {
            SetStatus("Нужно не меньше двух кадров.", error: true);
            return;
        }

        NativeSession? session = null;
        try
        {
            RefreshButtons(busy: true);
            BenchLogText.Clear();
            int n = _frameBytes.Count;
            Log($"BENCH stack={_width}x{_height} format={FormatDisplayName()} frames={n}");

            session = new NativeSession(_frameBytes, _width, _height, _bpp, _formatCode);
            _activeSession = session;

            // 1) Full stack, pyramid halo.
            var rp = await RunOnceAsync(
                session, n, Native.FlagAlign, "Тест: pyramid halo (полный)", 0, 30);
            if (!CheckRun(rp, "pyramid halo (полный)"))
                return;
            ShowResult(rp.Out, PyramidImage);
            Log(
                $"COMPARE algo=pyramid_halo wall_ms={WallMs(rp)} align_ms={rp.Stats.AlignMs} " +
                $"fusion_ms={rp.Stats.FusionMs} used={rp.Stats.FramesUsed}/{rp.Stats.FrameCount} " +
                $"ref={rp.Stats.ReferenceIndex + 1}");

            // 2) Full stack, depth map.
            var rd = await RunOnceAsync(
                session, n, Native.FlagAlign | Native.FlagDepthMap,
                "Тест: depth map (полный)", 30, 58);
            if (!CheckRun(rd, "depth map (полный)"))
                return;
            ShowResult(rd.Out, DepthImage);
            Log(
                $"COMPARE algo=depth_map wall_ms={WallMs(rd)} align_ms={rd.Stats.AlignMs} " +
                $"fusion_ms={rd.Stats.FusionMs} used={rd.Stats.FramesUsed}/{rd.Stats.FrameCount} " +
                $"ref={rd.Stats.ReferenceIndex + 1}");

            // 3) Fusion without alignment on subsets (slope + collapse estimate).
            if (!await SubsetBenchAsync(session, "pyramid_halo", 0u, 58, 78, n, new[] { 2, 4, 8, n }))
                return;
            if (!await SubsetBenchAsync(session, "depth_map", Native.FlagDepthMap, 78, 94, n, new[] { 2, 8, n }))
                return;

            // 4) Quality metrics from the two full-stack outputs.
            _progressLabel = "Тест: метрики качества";
            SetStatus("Тест: метрики качества…");
            StackProgress.Value = 96;
            var m = await Task.Run(() => QualityMetrics.Compare(rp.Out, rd.Out, _width, _height));
            Log($"COMPARE algo=pyramid_halo sharp_grad={F(m.Pyramid.Grad)} sharp_lap={F(m.Pyramid.Lap)}");
            Log($"COMPARE algo=depth_map sharp_grad={F(m.Depth.Grad)} sharp_lap={F(m.Depth.Lap)}");
            Log(
                $"COMPARE between_algos mean_abs_diff={F(m.MeanAbsDiff)} rms_diff={F(m.RmsDiff)} " +
                $"p95_abs_diff={m.P95AbsDiff.ToString(CultureInfo.InvariantCulture)}");
            Log(
                $"COMPARE tiles={m.PyramidTiles + m.DepthTiles + m.TieTiles} " +
                $"pyramid_sharper={m.PyramidTiles} depth_map_sharper={m.DepthTiles} ties={m.TieTiles} " +
                $"median_ratio_depth_over_pyramid={F(m.MedianTileRatio)}");
            Log("BENCH done");
            StackProgress.Value = 100;
            SetStatus("Тест завершён. Результаты — в панели ниже, картинки — над ней.");
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка теста: {ex.Message}", error: true);
            Log($"BENCH failed: {ex.Message}");
        }
        finally
        {
            _activeSession = null;
            session?.Dispose();
            RefreshButtons(busy: false);
        }
    }

    private async Task<bool> SubsetBenchAsync(
        NativeSession session, string algo, uint flags,
        double lo, double hi, int totalFrames, int[] subsets)
    {
        var ks = subsets
            .Where(k => k >= 2 && k <= totalFrames)
            .Distinct()
            .OrderBy(k => k)
            .ToList();
        var points = new List<(int K, double Ms)>();
        for (int idx = 0; idx < ks.Count; idx++)
        {
            int k = ks[idx];
            double s = lo + (hi - lo) * idx / Math.Max(1, ks.Count);
            double e = lo + (hi - lo) * (idx + 1) / Math.Max(1, ks.Count);
            var r = await RunOnceAsync(
                session, k, flags, $"Тест: {algo} без выравнивания, {k} кадров", s, e);
            if (!CheckRun(r, $"{algo} ({k} кадров без выравнивания)"))
                return false;
            points.Add((k, r.ElapsedSec * 1000.0));
            Log(
                $"BENCH fusion_noalign_algo={algo} frames={k} ms={WallMs(r)} " +
                $"fusion_ms={r.Stats.FusionMs}");
        }
        if (points.Count >= 2)
        {
            var (k1, t1) = points[0];
            var (k2, t2) = points[^1];
            if (k2 > k1)
            {
                double slope = (t2 - t1) / (k2 - k1);
                double intercept = Math.Max(0.0, t1 - slope * k1);
                Log(
                    $"BENCH fusion_noalign_algo={algo} per_frame_ms={slope.ToString("0", CultureInfo.InvariantCulture)} " +
                    $"collapse_est_ms={intercept.ToString("0", CultureInfo.InvariantCulture)}");
            }
        }
        return true;
    }

    private bool CheckRun(RunResult r, string what)
    {
        if (r.Code == 0)
            return true;
        if (r.Code == 5)
        {
            SetStatus("Тест отменён пользователем.", error: true);
            Log("BENCH cancelled");
        }
        else
        {
            string msg = $"Ошибка ({what}, код {r.Code}): {LastError()}";
            SetStatus(msg, error: true);
            Log($"BENCH failed: {msg}");
        }
        return false;
    }

    private async Task<RunResult> RunOnceAsync(
        NativeSession session, int frameCount, uint flags,
        string label, double progressLo, double progressHi)
    {
        session.ResetCancel();
        _progressLo = progressLo;
        _progressHi = progressHi;
        _progressLabel = label;
        SetStatus(label + "…");

        var parms = SsrParams.Default;
        parms.Flags = flags;
        var state = new RunState(
            session.Descs,
            frameCount,
            new byte[_width * _height * 3],
            parms,
            session.CancelPtr);
        SsrProgressCb callback = OnNativeProgress; // keeps the delegate alive via state
        state.Callback = callback;

        var stopwatch = Stopwatch.StartNew();
        int code = await Task.Run(() => CallNative(state));
        stopwatch.Stop();
        return new RunResult(code, state.OutPixels, state.Stats, stopwatch.Elapsed.TotalSeconds);
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        if (_activeSession != null)
        {
            _activeSession.RequestCancel();
            SetStatus("Отмена запрошена…");
        }
    }

    private void Copy_Click(object sender, RoutedEventArgs e)
    {
        string text = BenchLogText.Text;
        if (string.IsNullOrWhiteSpace(text))
            return;
        try
        {
            Clipboard.SetText(text);
            SetStatus("Результаты теста скопированы в буфер обмена.");
        }
        catch (Exception ex)
        {
            SetStatus($"Не удалось скопировать: {ex.Message}", error: true);
        }
    }

    private static int CallNative(RunState s) =>
        Native.ssr_stack(
            s.Descs,
            (uint)s.FrameCount,
            ref s.Parms,
            s.OutPixels,
            (uint)s.OutPixels.Length,
            ref s.Stats,
            s.Callback,
            IntPtr.Zero,
            s.CancelFlag);

    private sealed record RunResult(int Code, byte[] Out, SsrStats Stats, double ElapsedSec);

    /// <summary>
    /// Pinned view over the preloaded frame buffers plus the cancel
    /// byte, mirroring how the working program hands frames to the DLL:
    /// managed arrays stay put (GCHandleType.Pinned) for the whole
    /// session, descriptors carry raw pointers + stride/format.
    /// </summary>
    private sealed class NativeSession : IDisposable
    {
        private readonly List<GCHandle> _pins = new();
        private GCHandle _cancelHandle;

        public SsrFrameDesc[] Descs { get; }
        public byte[] CancelByte { get; } = new byte[1];
        public IntPtr CancelPtr { get; }

        public NativeSession(List<byte[]> frames, int width, int height, int bpp, uint format)
        {
            try
            {
                foreach (byte[] b in frames)
                    _pins.Add(GCHandle.Alloc(b, GCHandleType.Pinned));
                var descs = new SsrFrameDesc[frames.Count];
                for (int i = 0; i < descs.Length; i++)
                {
                    descs[i] = new SsrFrameDesc
                    {
                        Data = _pins[i].AddrOfPinnedObject(),
                        Width = (uint)width,
                        Height = (uint)height,
                        Stride = (uint)(width * bpp),
                        Format = format,
                    };
                }
                Descs = descs;
                _cancelHandle = GCHandle.Alloc(CancelByte, GCHandleType.Pinned);
                CancelPtr = _cancelHandle.AddrOfPinnedObject();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void ResetCancel() => CancelByte[0] = 0;

        public void RequestCancel() => Interlocked.Exchange(ref CancelByte[0], (byte)1);

        public void Dispose()
        {
            if (_cancelHandle.IsAllocated)
                _cancelHandle.Free();
            foreach (GCHandle pin in _pins)
            {
                if (pin.IsAllocated)
                    pin.Free();
            }
            _pins.Clear();
        }
    }

    private sealed class RunState(
        SsrFrameDesc[] descs,
        int frameCount,
        byte[] outPixels,
        SsrParams parms,
        IntPtr cancelFlag)
    {
        public SsrFrameDesc[] Descs = descs;
        public int FrameCount = frameCount;
        public byte[] OutPixels = outPixels;
        public SsrParams Parms = parms;
        public IntPtr CancelFlag = cancelFlag;
        public SsrStats Stats;
        public SsrProgressCb? Callback;
    }

    private void OnNativeProgress(IntPtr user, ref SsrProgress progress)
    {
        SsrProgress copy = progress;
        Dispatcher.InvokeAsync(() => ShowProgress(copy));
    }

    private void ShowProgress(SsrProgress ev)
    {
        (string name, int lo, int hi) = ev.Phase switch
        {
            0 => ("Выравнивание", 0, 35),
            1 => ("Пирамиды", 35, 55),
            2 => ("Слияние базы", 55, 65),
            3 => ("Слияние уровней", 65, 90),
            4 => ("Сборка результата", 90, 100),
            _ => ("Работа", 0, 100),
        };
        double bandPct = lo + (hi - lo) * ev.Percent / 100.0;
        StackProgress.Value = _progressLo + (_progressHi - _progressLo) * bandPct / 100.0;
        string text = $"{name}: {ev.Current}/{ev.Total} ({ev.Percent}%)…";
        SetStatus(string.IsNullOrEmpty(_progressLabel) ? text : $"{_progressLabel}: {text}");
    }

    private void ShowResult(byte[] bgr, System.Windows.Controls.Image target)
    {
        // Bgr24 -> BGRA32 for WPF.
        byte[] bgra = new byte[_width * _height * 4];
        for (int i = 0; i < _width * _height; i++)
        {
            bgra[i * 4 + 0] = bgr[i * 3 + 0];
            bgra[i * 4 + 1] = bgr[i * 3 + 1];
            bgra[i * 4 + 2] = bgr[i * 3 + 2];
            bgra[i * 4 + 3] = 255;
        }
        var bmp = BitmapSource.Create(
            _width, _height, 96, 96, PixelFormats.Bgra32, null, bgra, _width * 4);
        bmp.Freeze();
        target.Source = bmp;
    }

    private string LastError()
    {
        byte[] buf = new byte[512];
        uint n = Native.ssr_last_error_message(buf, (uint)buf.Length);
        int len = (int)Math.Min(n, (uint)buf.Length);
        return Encoding.UTF8.GetString(buf, 0, len).Trim('\0');
    }

    private void Log(string line)
    {
        BenchLogText.AppendText(line + Environment.NewLine);
        BenchLogText.ScrollToEnd();
    }

    private static string F(double v) => v.ToString("0.0000", CultureInfo.InvariantCulture);

    private static string WallMs(RunResult r) =>
        (r.ElapsedSec * 1000.0).ToString("0", CultureInfo.InvariantCulture);

    private void RefreshButtons(bool busy)
    {
        bool hasFrames = _frameBytes.Count >= 2;
        SelectFolderButton.IsEnabled = !busy;
        StackButton.IsEnabled = !busy && _dllOk && hasFrames;
        BenchButton.IsEnabled = !busy && _dllOk && hasFrames;
        CancelButton.IsEnabled = busy;
        CopyButton.IsEnabled = !busy && !string.IsNullOrWhiteSpace(BenchLogText.Text);
        AlgorithmCombo.IsEnabled = !busy;
        TiledCheckBox.IsEnabled = !busy;
    }

    private void SetStatus(string text, bool error = false)
    {
        StatusText.Text = text;
        StatusText.Foreground = error ? Brushes.Red : Brushes.Black;
    }
}
