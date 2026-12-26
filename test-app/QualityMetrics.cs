namespace ShineStackerRust.TestApp;

/// <summary>Sharpness proxies of one fused result (gray plane of Bgr24).</summary>
internal sealed class AlgoSharpness
{
    /// Mean |gradient| (central differences), interior pixels.
    public double Grad;

    /// Mean |Laplacian|, interior pixels.
    public double Lap;
}

/// <summary>Quality comparison of the two fused outputs.</summary>
internal sealed class ComparisonMetrics
{
    public AlgoSharpness Pyramid = new();
    public AlgoSharpness Depth = new();

    /// Mean absolute per-channel difference between the two results.
    public double MeanAbsDiff;

    /// RMS per-channel difference.
    public double RmsDiff;

    /// 95th percentile of the absolute per-channel difference.
    public double P95AbsDiff;

    /// Tiles (10x6 grid, 0.5% deadband) where each result is sharper.
    public int PyramidTiles;
    public int DepthTiles;
    public int TieTiles;

    /// Median per-tile gradient ratio (depth / pyramid).
    public double MedianTileRatio = 1.0;
}

/// <summary>
/// Quality metrics over packed Bgr24 results, mirroring the metrics the
/// Rust bench used to compute (sharpness, inter-algorithm differences,
/// per-tile sharpness win count). Pure loops over byte arrays;
/// deterministic single-threaded summation.
/// </summary>
internal static class QualityMetrics
{
    public static ComparisonMetrics Compare(byte[] pyramidBgr, byte[] depthBgr, int width, int height)
    {
        long expected = (long)width * height * 3;
        if (pyramidBgr.LongLength != expected || depthBgr.LongLength != expected)
            throw new ArgumentException(
                $"Expected {expected} bytes of Bgr24 for {width}x{height}, " +
                $"got pyramid={pyramidBgr.Length}, depth={depthBgr.Length}.");

        var result = new ComparisonMetrics
        {
            Pyramid = Sharpness(pyramidBgr, width, height),
            Depth = Sharpness(depthBgr, width, height),
        };

        // Per-channel absolute differences: mean, RMS, p95 via histogram.
        var hist = new long[256];
        double sum = 0.0;
        double sumSq = 0.0;
        for (int i = 0; i < pyramidBgr.Length; i++)
        {
            int d = Math.Abs(pyramidBgr[i] - depthBgr[i]);
            sum += d;
            sumSq += (double)d * d;
            hist[d]++;
        }
        double n = pyramidBgr.Length;
        result.MeanAbsDiff = sum / n;
        result.RmsDiff = Math.Sqrt(sumSq / n);
        long total = pyramidBgr.LongLength;
        long cum = 0;
        result.P95AbsDiff = 255;
        for (int v = 0; v < hist.Length; v++)
        {
            cum += hist[v];
            if (cum >= 0.95 * total)
            {
                result.P95AbsDiff = v;
                break;
            }
        }

        // Per-tile gradient comparison on a 10x6 grid.
        float[] gradP = GradPlane(pyramidBgr, width, height);
        float[] gradD = GradPlane(depthBgr, width, height);
        var ratios = new List<double>();
        for (int ty = 0; ty < 6; ty++)
        {
            for (int tx = 0; tx < 10; tx++)
            {
                int x0 = tx * width / 10;
                int x1 = (tx + 1) * width / 10;
                int y0 = ty * height / 6;
                int y1 = (ty + 1) * height / 6;
                double mp = TileMean(gradP, width, x0, x1, y0, y1);
                double md = TileMean(gradD, width, x0, x1, y0, y1);
                if (mp > 0)
                    ratios.Add(md / mp);
                if (mp >= md * 1.005)
                    result.PyramidTiles++;
                else if (md >= mp * 1.005)
                    result.DepthTiles++;
                else
                    result.TieTiles++;
            }
        }
        if (ratios.Count > 0)
        {
            ratios.Sort();
            result.MedianTileRatio = ratios[ratios.Count / 2];
        }

        return result;
    }

    private static double GrayAt(byte[] bgr, int width, int x, int y)
    {
        int i = (y * width + x) * 3;
        // BGR order (library output); OpenCV-compatible weights.
        return 0.114 * bgr[i] + 0.587 * bgr[i + 1] + 0.299 * bgr[i + 2];
    }

    private static AlgoSharpness Sharpness(byte[] bgr, int width, int height)
    {
        double gradSum = 0.0;
        double lapSum = 0.0;
        long count = 0;
        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                double c = GrayAt(bgr, width, x, y);
                double l = GrayAt(bgr, width, x - 1, y);
                double r = GrayAt(bgr, width, x + 1, y);
                double u = GrayAt(bgr, width, x, y - 1);
                double d = GrayAt(bgr, width, x, y + 1);
                gradSum += Math.Abs(0.5 * (r - l)) + Math.Abs(0.5 * (d - u));
                lapSum += Math.Abs(l + r + u + d - 4.0 * c);
                count++;
            }
        }
        return new AlgoSharpness
        {
            Grad = count > 0 ? gradSum / count : 0.0,
            Lap = count > 0 ? lapSum / count : 0.0,
        };
    }

    private static float[] GradPlane(byte[] bgr, int width, int height)
    {
        var plane = new float[(long)width * height];
        for (int y = 1; y < height - 1; y++)
        {
            int row = y * width;
            for (int x = 1; x < width - 1; x++)
            {
                double gx = GrayAt(bgr, width, x + 1, y) - GrayAt(bgr, width, x - 1, y);
                double gy = GrayAt(bgr, width, x, y + 1) - GrayAt(bgr, width, x, y - 1);
                plane[row + x] = (float)(Math.Abs(gx) + Math.Abs(gy));
            }
        }
        return plane;
    }

    private static double TileMean(float[] grad, int width, int x0, int x1, int y0, int y1)
    {
        double sum = 0.0;
        for (int y = y0; y < y1; y++)
        {
            int row = y * width;
            for (int x = x0; x < x1; x++)
                sum += grad[row + x];
        }
        long count = (long)(x1 - x0) * (y1 - y0);
        return count > 0 ? sum / count : 0.0;
    }
}
