using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics.Tensors;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace CorrosionMasker;

/// <summary>
/// Production-grade corrosion pixel classifier using ONNX model.
/// Converts RGB images to pixel-wise corrosion masks (H, C1, C2, C3, C4).
/// </summary>
public class CorrosionClassifier : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly int[] _classColors = {
        0x00FF00,     // H - Green
        0xFFFF00,     // C1 - Yellow
        0xFFA500,     // C2 - Orange
        0xFF0000,     // C3 - Red
        0x8B0000      // C4 - Dark Red
    };
    
    private readonly string[] _classNames = { "H", "C1", "C2", "C3", "C4" };

    public CorrosionClassifier(string modelPath)
    {
        var sessionOptions = new SessionOptions();
        sessionOptions.RegisterOrtApis();
        
        // Use CPU execution provider
        sessionOptions.AppendExecutionProvider_CPU(0);
        
        _session = new InferenceSession(modelPath, sessionOptions);
        _inputName = _session.InputMetadata.Keys.First();
        
        Console.WriteLine($"Model loaded: {_session.InputMetadata[_inputName].Dimensions.Length}D input");
    }

    /// <summary>
    /// Run inference on an image and save outputs.
    /// </summary>
    public void ProcessImage(string imagePath, string outputDir, int batchSize = 10000, bool benchmark = false)
    {
        Directory.CreateDirectory(outputDir);
        
        Console.WriteLine("=== Corrosion Pixel Classification ===");
        Console.WriteLine($"Image: {imagePath}");
        
        // Load image
        using var img = new Mat(imagePath);
        if (img.Channels() == 4)
        {
            Cv2.CvtColor(img, img, ColorConversionCodes.BGRA2BGR);
        }
        
        int height = img.Height;
        int width = img.Width;
        int numPixels = height * width;
        
        Console.WriteLine($"Image size: {width}x{height} ({numPixels:N0} pixels)");
        
        // Extract features
        var stopwatch = Stopwatch.StartNew();
        float[][] features = ExtractColorFeatures(img);
        stopwatch.Stop();
        Console.WriteLine($"Feature extraction: {stopwatch.ElapsedMilliseconds}ms");
        
        // Run inference
        stopwatch.Restart();
        int[] predictions = RunInference(features, batchSize);
        stopwatch.Stop();
        Console.WriteLine($"Inference: {stopwatch.ElapsedMilliseconds}ms");
        
        if (benchmark)
        {
            double pixelsPerSecond = numPixels / (stopwatch.ElapsedMilliseconds / 1000.0);
            Console.WriteLine($"Throughput: {pixelsPerSecond:N0} pixels/sec");
        }
        
        // Reshape predictions to mask
        byte[,] mask = new byte[height, width];
        for (int i = 0; i < numPixels; i++)
        {
            int y = i / width;
            int x = i % width;
            mask[y, x] = (byte)(predictions[i] - 1); // 0-indexed for storage
        }
        
        // Save outputs
        Console.WriteLine("Saving outputs...");
        
        // Save mask
        using var maskMat = new Mat(height, width, MatType.CV_8UC1);
        unsafe
        {
            fixed (byte* ptr = mask)
            {
                Buffer.MemoryCopy(ptr, maskMat.Data, height * width, height * width);
            }
        }
        Cv2.ImWrite(Path.Combine(outputDir, "mask.png"), maskMat);
        Console.WriteLine($"Mask saved to {Path.Combine(outputDir, "mask.png")}");
        
        // Create and save overlay
        using var overlay = CreateOverlay(img, mask);
        Cv2.ImWrite(Path.Combine(outputDir, "overlay.png"), overlay);
        Console.WriteLine($"Overlay saved to {Path.Combine(outputDir, "overlay.png")}");
        
        // Compute and save statistics
        var stats = ComputeStats(mask);
        var jsonOptions = new JsonSerializerOptions { WriteIndented = true };
        string json = JsonSerializer.Serialize(stats, jsonOptions);
        File.WriteAllText(Path.Combine(outputDir, "stats.json"), json);
        Console.WriteLine($"Statistics saved to {Path.Combine(outputDir, "stats.json")}");
        
        // Print summary
        Console.WriteLine("\n=== Prediction Summary ===");
        foreach (var className in _classNames)
        {
            var s = stats[className];
            Console.WriteLine($"  {className}: {s.Count:N0} pixels ({s.Percentage:P2})");
        }
    }

    /// <summary>
    /// Extract color features from BGR image (OpenCV format).
    /// Matches Python/MATLAB preprocessing exactly.
    /// </summary>
    private float[][] ExtractColorFeatures(Mat img)
    {
        int height = img.Height;
        int width = img.Width;
        int numPixels = height * width;
        
        // Convert to Lab and HSV
        using var labImg = new Mat();
        using var hsvImg = new Mat();
        Cv2.CvtColor(img, labImg, ColorConversionCodes.BGR2Lab);
        Cv2.CvtColor(img, hsvImg, ColorConversionCodes.BGR2HSV);
        
        // Access pixel data
        var labData = labImg.ToArray<float>();
        var hsvData = hsvImg.ToArray<float>();
        
        // OpenCV Lab: L in [0,100], a,b in [-128,127] but stored as [0,255]
        // OpenCV HSV: H in [0,180], S,V in [0,255]
        
        float[][] features = new float[numPixels][];
        
        for (int i = 0; i < numPixels; i++)
        {
            // Lab values (OpenCV stores as float)
            float L = labData[i * 3 + 0];      // Already 0-100
            float a = labData[i * 3 + 1] - 128f; // Convert from 0-255 to -128-127
            float b = labData[i * 3 + 2] - 128f;
            
            // HSV values
            float H = hsvData[i * 3 + 0] * 2f;   // OpenCV H is 0-180, convert to 0-360
            float S = hsvData[i * 3 + 1] / 2.55f; // OpenCV S is 0-255, convert to 0-100
            float V = hsvData[i * 3 + 2] / 2.55f; // OpenCV V is 0-255, convert to 0-100
            
            // Delta = sqrt(a^2 + b^2)
            float delta = (float)Math.Sqrt(a * a + b * b);
            
            // Normalize to [0, 1] - same as Python/MATLAB
            features[i] = new float[7]
            {
                L / 100f,                    // L: 0-100 -> 0-1
                (a + 128f) / 255f,           // a: -128-127 -> 0-1
                (b + 128f) / 255f,           // b: -128-127 -> 0-1
                H / 360f,                    // H: 0-360 -> 0-1
                S / 100f,                    // S: 0-100 -> 0-1
                V / 100f,                    // V: 0-100 -> 0-1
                delta / 100f                 // delta: ~0-100 -> 0-1
            };
        }
        
        return features;
    }

    /// <summary>
    /// Run batched ONNX inference.
    /// </summary>
    private int[] RunInference(float[][] features, int batchSize)
    {
        int numSamples = features.Length;
        int[] predictions = new int[numSamples];
        
        for (int startIdx = 0; startIdx < numSamples; startIdx += batchSize)
        {
            int endIdx = Math.Min(startIdx + batchSize, numSamples);
            int batchCount = endIdx - startIdx;
            
            // Create tensor [batch, 7]
            var tensor = new DenseTensor<float>(new[] { batchCount, 7 });
            for (int i = 0; i < batchCount; i++)
            {
                for (int j = 0; j < 7; j++)
                {
                    tensor[0, i, j] = features[startIdx + i][j];
                }
            }
            
            // Prepare inputs
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(_inputName, tensor)
            };
            
            // Run inference
            using (var results = _session.Run(inputs))
            {
                var output = results.First().AsTensor<float>();
                
                // Get predictions (argmax)
                for (int i = 0; i < batchCount; i++)
                {
                    int maxIdx = 0;
                    float maxValue = output[0, i, 0];
                    for (int j = 1; j < 5; j++)
                    {
                        if (output[0, i, j] > maxValue)
                        {
                            maxValue = output[0, i, j];
                            maxIdx = j;
                        }
                    }
                    predictions[startIdx + i] = maxIdx + 1; // 1-indexed
                }
            }
            
            Console.Write($"  Processed {endIdx:N0}/{numSamples:N0} pixels\r");
        }
        Console.WriteLine();
        
        return predictions;
    }

    /// <summary>
    /// Create overlay visualization with color legend.
    /// </summary>
    private Mat CreateOverlay(Mat img, byte[,] mask)
    {
        int height = img.Height;
        int width = img.Width;
        
        using var overlay = img.Clone();
        double alpha = 0.5;
        
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                byte classIdx = mask[y, x];
                if (classIdx >= 0 && classIdx < 5)
                {
                    int color = _classColors[classIdx];
                    byte r = (byte)(color >> 16);
                    byte g = (byte)(color >> 8);
                    byte b = (byte)color;
                    
                    Vec3b original = overlay.At<Vec3b>(y, x);
                    byte newB = (byte)((1 - alpha) * original.Item0 + alpha * b);
                    byte newG = (byte)((1 - alpha) * original.Item1 + alpha * g);
                    byte newR = (byte)((1 - alpha) * original.Item2 + alpha * r);
                    
                    overlay.Set(y, x, new Vec3b(newB, newG, newR));
                }
            }
        }
        
        return overlay;
    }

    /// <summary>
    /// Compute pixel statistics per class.
    /// </summary>
    private Dictionary<string, ClassStats> ComputeStats(byte[,] mask)
    {
        int height = mask.GetLength(0);
        int width = mask.GetLength(1);
        int totalPixels = height * width;
        
        var stats = new Dictionary<string, ClassStats>();
        
        for (int i = 0; i < 5; i++)
        {
            int count = 0;
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (mask[y, x] == i) count++;
                }
            }
            
            stats[_classNames[i]] = new ClassStats
            {
                Count = count,
                Percentage = (double)count / totalPixels
            };
        }
        
        return stats;
    }

    public void Dispose()
    {
        _session?.Dispose();
    }
}

public class ClassStats
{
    public int Count { get; set; }
    public double Percentage { get; set; }
}

public class Program
{
    public static int Main(string[] args)
    {
        var modelOption = new Option<string>("--model", "Path to ONNX model") { IsRequired = true };
        var imageOption = new Option<string>("--image", "Path to input image") { IsRequired = true };
        var outOption = new Option<string>("--out", "Output directory") { IsRequired = true };
        var batchSizeOption = new Option<int>("--batch-size", () => 10000, "Batch size for inference");
        var benchmarkOption = new Option<bool>("--benchmark", () => false, "Run benchmark mode");
        
        var command = new RootCommand("Corrosion pixel classifier")
        {
            modelOption, imageOption, outOption, batchSizeOption, benchmarkOption
        };
        
        command.SetHandler((model, image, outDir, batchSize, benchmark) =>
        {
            try
            {
                using var classifier = new CorrosionClassifier(model);
                classifier.ProcessImage(image, outDir, batchSize, benchmark);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error: {ex.Message}");
                Environment.Exit(1);
            }
        }, modelOption, imageOption, outOption, batchSizeOption, benchmarkOption);
        
        return command.InvokeAsync(args).Result;
    }
}
