# Нативная DLL: контракт интеграции с .NET (решение 2026-12-26)

Интеграция внутреннего EDF-движка с .NET-приложением — **своя нативная
DLL** (Rust `cdylib`, стабильный C ABI, P/Invoke). Это не механизм
загрузки пользовательских методик: DLL — часть приложения, поставляется
вместе с ним.

## Сборка

```console
cargo build --release            # Linux: target/release/libshine_stacker_rust.so
# Windows (rustup, target x86_64-pc-windows-msvc — по умолчанию):
cargo build --release            # target/release/shine_stacker_rust.dll
```

Вместе с приложением поставляются DLL и тексты `LICENSE`/`NOTICE` (LGPL-3.0,
см. `PROVENANCE.md`). DLL зависит только от системных библиотек CRT.

## ABI

Экспорты: `ssr_version`, `ssr_stack`, `ssr_last_error_message`, `ssr_clear_last_error`.

- `ssr_version()` → `(major<<16)|(minor<<8)|patch` (сейчас `0x000200` = 0.2.0).
- `ssr_stack(frames, frame_count, params, out_pixels, out_capacity,
  out_stats, progress_cb, progress_user, cancel_flag) -> i32`

Структуры — в `src/ffi.rs` (`SsrFrameDesc`, `SsrParams`, `SsrStats`,
`SsrProgress`), все `#[repr(C)]`, выравнивание как в C.

Входные форматы кадра (u8): `0=Gray8`, `1=Bgr24`, `2=Bgr32` (4-й байт
игнорируется — это padding, не альфа; в sample-кадрах он 0), `3=Rgb24`.
Страйд учитывается. Выход всегда плотно упакованный **Bgr24**
(`stride = width*3`), буфер выделяет вызывающий.

`SsrParams` (нулевой указатель или нулевые поля = дефолты):
`min_size=32`, `gen_kernel=0.4`, `max_features=500`, `min_good_matches=20`,
`ransac_threshold=3.0`, `ransac_seed=12345`, `flags`: бит0 `SSR_FLAG_ALIGN`
(выравнивание включено; 0 — прямое слияние без выравнивания).

Коды возврата: `0 OK`, `1 INVALID_ARG`, `2 DIMENSION_MISMATCH`,
`3 TOO_FEW_FRAMES` (<2), `4 NO_FRAME_ALIGNED`, `5 CANCELLED`,
`6 OUTPUT_TOO_SMALL`, `7 INTERNAL` (паника перехвачена на границе).
Текст ошибки — `ssr_last_error_message(buf, len)` (потоковая, буфер вызывающего).

### Владение и потоки

- Библиотека не выделяет память, которую должен освобождать вызывающий.
- Входные буферы вызывающий держит неподвижными на время вызова
  (pinned `GCHandle` / `fixed`).
- `ssr_stack` блокирующий: вызывать с фонового потока.
- Прогресс: колбэк вызывается на потоке вызова; делегат .NET обязан жить
  всё время вызова (переменная в стеке кадра), внутри — только тонкий
  маршалинг в UI-поток/очередь.
- Отмена: `cancel_flag` — указатель на байт вызывающего; Rust поллит его
  watcher-потоком (5 мс) во внутренний атомик и возвращает `SSR_CANCELLED`.
  Указатель должен оставаться валиден до возврата из `ssr_stack`.

## Пример вызова из C# (каркас)

```csharp
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)]
struct SsrFrameDesc
{
    public IntPtr Data; public uint Width; public uint Height;
    public uint Stride; public uint Format; // 2 = Bgr32
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
struct SsrParams
{
    public uint MinSize; public float GenKernel;
    public uint MaxFeatures; public uint MinGoodMatches;
    public double RansacThreshold; public ulong RansacSeed;
    public uint Flags; // 1 = align
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
struct SsrStats
{
    public uint FrameCount; public uint FramesUsed;
    public uint ReferenceIndex; public uint Reserved;
    public ulong AlignMs; public ulong FusionMs;
}

[StructLayout(LayoutKind.Sequential)]
struct SsrProgress { public uint Phase, Current, Total, Percent; }

delegate void SsrProgressCb(IntPtr user, ref SsrProgress ev);

static class Native
{
    [DllImport("shine_stacker_rust", CallingConvention = CallingConvention.Cdecl)]
    public static extern int ssr_stack(
        SsrFrameDesc[] frames, uint frame_count, ref SsrParams parms,
        byte[] out_pixels, uint out_capacity, ref SsrStats stats,
        SsrProgressCb? cb, IntPtr user, IntPtr cancel_flag);
}
```

Для `cancel_flag` в вызывающем коде: `var cancelByte = new byte[1];`
+ `GCHandle.Alloc(cancelByte, GCHandleType.Pinned)`, адрес —
`handle.AddrOfPinnedObject()`; отмена — запись `1` в этот байт
(потокобезопасно обычной записью). Не забыть `handle.Free()` после вызова.

## Текущие ограничения (честно)

- Только u8-вход (как Sharp); 16-бит — следующим этапом.
- Конверсия потоковая: входные кадры остаются borrowed-буферами
  вызывающего, gray- и цвет-конверсия — по одному кадру на этапах
  выравнивания и fusion, всё множество кадров во f32 не материализуется.
- Параллелизм: строки blur/warp считаются scoped-потоками std
  (до 8 потоков); детектор фич однопоточный, но оптимизирован
  (предрасчёт градиентов + separable box-sum). Точного OpenCV ORB
  и SIFT fallback пока нет.
- Производительность (sample-стек 20×1920×1080 через `ssr_stack`,
  песочница, 2 ядра): ~48 с (align ~19 с + fusion ~29 с), прирост
  пиковой памяти библиотеки ~200 МиБ сверх буферов вызывающего.
