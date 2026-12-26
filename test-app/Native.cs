using System.Runtime.InteropServices;

namespace ShineStackerRust.TestApp;

/// P/Invoke declarations for the Rust native library (see docs/NATIVE_DLL.md).
internal static class Native
{
    public const string Dll = "shine_stacker_rust";

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ssr_version")]
    public static extern uint ssr_version();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ssr_stack")]
    public static extern int ssr_stack(
        [In] SsrFrameDesc[] frames,
        uint frameCount,
        ref SsrParams parms,
        byte[] outPixels,
        uint outCapacity,
        ref SsrStats stats,
        SsrProgressCb? progress,
        IntPtr user,
        IntPtr cancelFlag);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl, EntryPoint = "ssr_last_error_message")]
    public static extern uint ssr_last_error_message(byte[] buf, uint len);
}

[StructLayout(LayoutKind.Sequential)]
internal struct SsrFrameDesc
{
    public IntPtr Data;
    public uint Width;
    public uint Height;
    public uint Stride;
    public uint Format; // 0=Gray8 1=Bgr24 2=Bgr32 3=Rgb24
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal struct SsrParams
{
    public uint MinSize;
    public float GenKernel;
    public uint MaxFeatures;
    public uint MinGoodMatches;
    public double RansacThreshold;
    public ulong RansacSeed;
    public uint Flags; // bit0 = align

    public static SsrParams Default => new()
    {
        MinSize = 32,
        GenKernel = 0.4f,
        MaxFeatures = 500,
        MinGoodMatches = 20,
        RansacThreshold = 3.0,
        RansacSeed = 12345,
        Flags = 1,
    };
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal struct SsrStats
{
    public uint FrameCount;
    public uint FramesUsed;
    public uint ReferenceIndex;
    public uint Reserved;
    public ulong AlignMs;
    public ulong FusionMs;
}

[StructLayout(LayoutKind.Sequential)]
internal struct SsrProgress
{
    public uint Phase; // 0=Aligning 1=BuildingPyramids 2=FusingBase 3=FusingLevels 4=Collapsing
    public uint Current;
    public uint Total;
    public uint Percent;
}

internal delegate void SsrProgressCb(IntPtr user, ref SsrProgress progress);
