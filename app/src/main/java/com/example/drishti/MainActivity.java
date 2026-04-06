package com.example.drishti;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.media.Image;
import android.os.Build;
import android.os.Bundle;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.speech.tts.TextToSpeech;
import android.util.Log;
import android.util.Size;
import android.view.View;
import android.widget.Button;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.OptIn;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.*;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.tensorflow.lite.Interpreter;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "DRISHTI_DETECTION";

    private PreviewView previewView;
    private Button btnStart;
    private ExecutorService cameraExecutor;

    private Interpreter tflite;
    private List<String> labels = new ArrayList<>();

    private TextToSpeech tts;

    private static final int CAMERA_PERMISSION = 100;

    private boolean started = false;
    private long lastSpoken = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        btnStart = findViewById(R.id.btnStart);

        cameraExecutor = Executors.newSingleThreadExecutor();

        initTTS();
        loadModel();
        loadLabels();

        btnStart.setOnClickListener(v -> {
            if (!started) {
                started = true;
                vibrate();
                speak("Start detection");
                btnStart.setEnabled(false);
                checkPermission();
            }
        });
    }

    // ================= MODEL =================

    private void loadModel() {
        try {
            ByteBuffer buffer = loadModelFile();
            tflite = new Interpreter(buffer);
            Log.d(TAG, "Model Loaded Successfully");
        } catch (Exception e) {
            Log.e(TAG, "Model Load Failed", e);
            Toast.makeText(this, "Model load failed", Toast.LENGTH_LONG).show();
        }
    }

    private ByteBuffer loadModelFile() throws IOException {

        InputStream is = getAssets().open("model.tflite");
        byte[] model = new byte[is.available()];
        is.read(model);
        is.close();

        ByteBuffer buffer = ByteBuffer.allocateDirect(model.length);
        buffer.order(ByteOrder.nativeOrder());
        buffer.put(model);

        return buffer;
    }

    private void loadLabels() {
        try {
            BufferedReader reader = new BufferedReader(
                    new InputStreamReader(getAssets().open("labels.txt")));

            String line;
            while ((line = reader.readLine()) != null) {
                labels.add(line);
            }

            reader.close();
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    // ================= CAMERA =================

    private void checkPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {

            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.CAMERA},
                    CAMERA_PERMISSION);

        } else {
            startCamera();
        }
    }

    @OptIn(markerClass = ExperimentalGetImage.class)
    private void startCamera() {

        runOnUiThread(() -> btnStart.setVisibility(View.GONE));

        ListenableFuture<ProcessCameraProvider> future =
                ProcessCameraProvider.getInstance(this);

        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();

                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis analysis =
                        new ImageAnalysis.Builder()
                                .setTargetResolution(new Size(224, 224))
                                .setBackpressureStrategy(
                                        ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .build();

                analysis.setAnalyzer(cameraExecutor, this::analyzeImage);

                provider.unbindAll();

                provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis);

            } catch (Exception e) {
                e.printStackTrace();
            }

        }, ContextCompat.getMainExecutor(this));
    }

    // ================= ANALYZE =================

    @ExperimentalGetImage
    private void analyzeImage(ImageProxy proxy) {

        Image image = proxy.getImage();

        if (image == null || tflite == null || labels.isEmpty()) {
            proxy.close();
            return;
        }

        Bitmap bitmap = yuvToBitmap(image);

        if (bitmap == null) {
            proxy.close();
            return;
        }

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true);

        // FLOAT INPUT
        float[][][][] input = new float[1][224][224][3];

        for (int y = 0; y < 224; y++) {
            for (int x = 0; x < 224; x++) {

                int px = resized.getPixel(x, y);

                input[0][y][x][0] = ((px >> 16) & 0xFF) / 255.0f;
                input[0][y][x][1] = ((px >> 8) & 0xFF) / 255.0f;
                input[0][y][x][2] = (px & 0xFF) / 255.0f;
            }
        }

        int outputSize = tflite.getOutputTensor(0).shape()[1];
        float[][] output = new float[1][outputSize];

        try {

            tflite.run(input, output);

            int max = 0;
            for (int i = 1; i < outputSize; i++) {
                if (output[0][i] > output[0][max]) {
                    max = i;
                }
            }

            String detectedLabel = labels.get(max);
            float confidence = output[0][max];

            Log.d(TAG, "Detected: " + detectedLabel + " | Confidence: " + confidence);

            if (confidence > 0.6) {
                speak(detectedLabel);
            }

        } catch (Exception e) {
            Log.e(TAG, "Detection Error", e);
        }

        proxy.close();
    }

    // ================= UTIL =================

    private Bitmap yuvToBitmap(Image image) {
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream();

            byte[] y = new byte[image.getPlanes()[0].getBuffer().remaining()];
            byte[] u = new byte[image.getPlanes()[1].getBuffer().remaining()];
            byte[] v = new byte[image.getPlanes()[2].getBuffer().remaining()];

            image.getPlanes()[0].getBuffer().get(y);
            image.getPlanes()[1].getBuffer().get(u);
            image.getPlanes()[2].getBuffer().get(v);

            byte[] nv21 = new byte[y.length + u.length + v.length];

            System.arraycopy(y, 0, nv21, 0, y.length);
            System.arraycopy(v, 0, nv21, y.length, v.length);
            System.arraycopy(u, 0, nv21, y.length + v.length, u.length);

            YuvImage yuv = new YuvImage(
                    nv21,
                    ImageFormat.NV21,
                    image.getWidth(),
                    image.getHeight(),
                    null);

            yuv.compressToJpeg(
                    new Rect(0, 0, image.getWidth(), image.getHeight()),
                    90,
                    out);

            byte[] bytes = out.toByteArray();

            return android.graphics.BitmapFactory
                    .decodeByteArray(bytes, 0, bytes.length);

        } catch (Exception e) {
            return null;
        }
    }

    // ================= TTS =================

    private void initTTS() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.US);
            }
        });
    }

    private void speak(String text) {
        long now = System.currentTimeMillis();
        if (now - lastSpoken < 3000) return;
        lastSpoken = now;

        if (tts != null) {
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, null);
        }
    }

    private void vibrate() {
        Vibrator vibrator = (Vibrator) getSystemService(VIBRATOR_SERVICE);

        if (vibrator != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(
                        VibrationEffect.createOneShot(200,
                                VibrationEffect.DEFAULT_AMPLITUDE));
            } else {
                vibrator.vibrate(200);
            }
        }
    }

    // ================= PERMISSION =================

    @Override
    public void onRequestPermissionsResult(int code,
                                           @NonNull String[] p,
                                           @NonNull int[] r) {

        super.onRequestPermissionsResult(code, p, r);

        if (code == CAMERA_PERMISSION &&
                r.length > 0 &&
                r[0] == PackageManager.PERMISSION_GRANTED) {

            startCamera();

        } else {
            Toast.makeText(this,
                    "Camera permission required",
                    Toast.LENGTH_LONG).show();
        }
    }

    @Override
    protected void onDestroy() {
        if (tts != null) tts.shutdown();
        if (cameraExecutor != null) cameraExecutor.shutdown();
        super.onDestroy();
    }
}