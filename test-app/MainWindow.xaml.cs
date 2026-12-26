using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace ShineStackerRust.TestApp;

public partial class MainWindow : Window
{
    private readonly List<byte[]> _frameBytes = new();
    private int _width;
    private int _height;
    private int _bpp;
    private uint _formatCode;
    private bool _dllOk;
    private byte[]? _activeCancelByte;

    public MainWindow()
    {
        InitializeComponent();
        Loaded += OnLoaded;
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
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
            SetStatus(
                $"Не удалось загрузить shine_stacker_rust.dll ({ex.Message}). " +
                "Соберите библиотеку (cargo build --release) и положите DLL рядом с exe.",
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
            SetStatus($"Загружено кадров: {_frameBytes.Count}. Нажмите «Запустить стекинг».");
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
            $"Стек: {_width}×{_height}, формат {_formatCode switch { 2u => "Bgr32", 1u => "Bgr24", _ => "Gray8" }}, " +
            $"кадров: {_frameBytes.Count}, объём исходников: ~{totalMb} МБ. " +
            "На время стекинга буферы закреплены (pinned), кнопка «Отмена» останавливает работу.";
    }

    private void ClearLoaded()
    {
        _frameBytes.Clear();
        ResultImage.Source = null;
        StackProgress.Value = 0;
    }

    private async void Stack_Click(object sender, RoutedEventArgs e)
    {
        if (_frameBytes.Count < 2)
        {
            SetStatus("Нужно не меньше двух кадров.", error: true);
            return;
        }

        var pins = new List<GCHandle>();
        GCHandle cancelHandle = default;
        bool cancelPinned = false;
        try
        {
            RefreshButtons(busy: true);
            StackProgress.Value = 0;
            SetStatus("Стекинг запущен…");

            pins = _frameBytes.Select(b => GCHandle.Alloc(b, GCHandleType.Pinned)).ToList();
            var descs = new SsrFrameDesc[_frameBytes.Count];
            for (int i = 0; i < descs.Length; i++)
            {
                descs[i] = new SsrFrameDesc
                {
                    Data = pins[i].AddrOfPinnedObject(),
                    Width = (uint)_width,
                    Height = (uint)_height,
                    Stride = (uint)(_width * _bpp),
                    Format = _formatCode,
                };
            }

            var cancelByte = new byte[1];
            _activeCancelByte = cancelByte;
            cancelHandle = GCHandle.Alloc(cancelByte, GCHandleType.Pinned);
            cancelPinned = true;

            var state = new RunState(
                descs,
                new byte[_width * _height * 3],
                SsrParams.Default,
                cancelHandle.AddrOfPinnedObject());

            var stopwatch = Stopwatch.StartNew();
            SsrProgressCb callback = OnNativeProgress; // keeps the delegate alive via state
            state.Callback = callback;
            int code = await Task.Run(() => CallNative(state));
            stopwatch.Stop();

            if (code == 0)
            {
                ShowResult(state.OutPixels);
                StackProgress.Value = 100;
                SetStatus(
                    $"Готово за {stopwatch.Elapsed.TotalSeconds:0.0} с: использовано кадров " +
                    $"{state.Stats.FramesUsed}/{state.Stats.FrameCount}, опорный кадр " +
                    $"{state.Stats.ReferenceIndex + 1}; align {state.Stats.AlignMs} мс, fusion {state.Stats.FusionMs} мс.");
            }
            else if (code == 5)
            {
                SetStatus("Стекинг отменён пользователем.", error: true);
            }
            else
            {
                SetStatus($"Ошибка стекинга (код {code}): {LastError()}", error: true);
            }
        }
        catch (Exception ex)
        {
            SetStatus($"Ошибка: {ex}", error: true);
        }
        finally
        {
            foreach (GCHandle pin in pins)
            {
                if (pin.IsAllocated) pin.Free();
            }
            if (cancelPinned && cancelHandle.IsAllocated) cancelHandle.Free();
            _activeCancelByte = null;
            RefreshButtons(busy: false);
        }
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        if (_activeCancelByte is { Length: > 0 } b)
        {
            Interlocked.Exchange(ref b[0], (byte)1);
            SetStatus("Отмена запрошена…");
        }
    }

    private static int CallNative(RunState s) =>
        Native.ssr_stack(
            s.Descs,
            (uint)s.Descs.Length,
            ref s.Parms,
            s.OutPixels,
            (uint)s.OutPixels.Length,
            ref s.Stats,
            s.Callback,
            IntPtr.Zero,
            s.CancelFlag);

    private sealed class RunState(
        SsrFrameDesc[] descs,
        byte[] outPixels,
        SsrParams parms,
        IntPtr cancelFlag)
    {
        public SsrFrameDesc[] Descs = descs;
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
        double pct = lo + (hi - lo) * ev.Percent / 100.0;
        StackProgress.Value = pct;
        SetStatus($"{name}: {ev.Current}/{ev.Total} ({ev.Percent}%)…");
    }

    private void ShowResult(byte[] bgr)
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
        ResultImage.Source = bmp;
    }

    private string LastError()
    {
        byte[] buf = new byte[512];
        uint n = Native.ssr_last_error_message(buf, (uint)buf.Length);
        int len = (int)Math.Min(n, (uint)buf.Length);
        return Encoding.UTF8.GetString(buf, 0, len).Trim('\0');
    }

    private void RefreshButtons(bool busy)
    {
        SelectFolderButton.IsEnabled = !busy;
        StackButton.IsEnabled = !busy && _dllOk && _frameBytes.Count >= 2;
        CancelButton.IsEnabled = busy;
    }

    private void SetStatus(string text, bool error = false)
    {
        StatusText.Text = text;
        StatusText.Foreground = error ? Brushes.Red : Brushes.Black;
    }
}
