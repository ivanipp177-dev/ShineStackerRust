using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;

namespace ShineStackerRust.TestApp;

/// P/Invoke declarations for the Rust native library (see docs/NATIVE_DLL.md).
internal static class Native
{
    public const string Dll = "shine_stacker_rust";

    /// SsrParams.Flags: bit0 = align before fusion.
    public const uint FlagAlign = 1;
    /// SsrParams.Flags: bit1 = depth-map fusion instead of pyramid halo.
    public const uint FlagDepthMap = 2;
    /// SsrParams.Flags: bit2 = tiled fusion for large (~20 MP) frames.
    public const uint FlagTiled = 4;

    static Native()
    {
        // Probe for the DLL before any P/Invoke: next to the exe first,
        // then in <repo>\target\release walking up from the exe dir
        // (covers the usual case where the app was built before the DLL).
        foreach (string candidate in CandidatePaths())
        {
            if (File.Exists(candidate))
            {
                NativeLibrary.Load(candidate);
                return;
            }
        }
    }

    public static IEnumerable<string> CandidatePaths()
    {
        yield return Path.Combine(AppContext.BaseDirectory, "shine_stacker_rust.dll");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++)
        {
            yield return Path.Combine(dir.FullName, "target", "release", "shine_stacker_rust.dll");
            dir = dir.Parent;
        }
    }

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
    public uint Flags; // bit0 = align, bit1 = depth-map fusion

    public static SsrParams Default => new()
    {
        MinSize = 32,
        GenKernel = 0.4f,
        MaxFeatures = 500,
        MinGoodMatches = 20,
        RansacThreshold = 3.0,
        RansacSeed = 12345,
        Flags = Native.FlagAlign,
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
