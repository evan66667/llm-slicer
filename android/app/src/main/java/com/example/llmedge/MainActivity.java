package com.example.llmedge;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.os.Bundle;
import android.text.TextUtils;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.Spinner;
import android.widget.TextView;

import java.util.Locale;

/**
 * 端侧模型预算器：把 llm_slicer 里的代价公式搬进 Android。
 * 单一设备（无 NVLink）做不了 TP，所以这里只算"一次前向要读多少字节"这笔账。
 */
public class MainActivity extends Activity {

    private static final double GIB = 1024.0 * 1024.0 * 1024.0;
    private static final double RUNTIME_GIB = 0.5;   // 运行时固定开销（KV/激活之外）

    /** 与 llm_slicer.cost_model.ModelSpec 同构：只保留影响字节数的字段。 */
    private static final class Model {
        final String name;
        final int layers, hidden, heads, kvHeads, intermediate, vocab;

        Model(String name, int layers, int hidden, int heads, int kvHeads, int intermediate, int vocab) {
            this.name = name;
            this.layers = layers;
            this.hidden = hidden;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.intermediate = intermediate;
            this.vocab = vocab;
        }

        int headDim() {
            return hidden / heads;
        }

        long paramsPerLayer() {
            long attn = 2L * hidden * hidden + 2L * hidden * kvHeads * headDim();
            long mlp = 3L * hidden * intermediate;
            return attn + mlp;
        }

        long totalParams() {
            return (long) layers * paramsPerLayer() + 2L * vocab * hidden;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static final Model[] MODELS = {
            new Model("LLaMA-2-70B (80L/8192)", 80, 8192, 64, 8, 28672, 32000),
            new Model("LLaMA-2-7B  (32L/4096)", 32, 4096, 32, 32, 11008, 32000),
            new Model("Qwen2.5-1.5B (28L/1536)", 28, 1536, 12, 2, 8960, 151936),
            new Model("Llama-3.2-1B (16L/2048)", 16, 2048, 32, 8, 8192, 128256),
            new Model("Qwen2.5-0.5B (24L/896)", 24, 896, 14, 2, 4864, 151936),
    };

    private static final String[] BITS = {"16 bit (bf16)", "8 bit (int8)", "4 bit (int4)"};
    private static final int[] BITS_VALUE = {16, 8, 4};

    private TextView tvDevice, tvResult;
    private Spinner spModel, spBits;
    private EditText etSeq, etBw;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        tvDevice = findViewById(R.id.tvDevice);
        tvResult = findViewById(R.id.tvResult);
        spModel = findViewById(R.id.spModel);
        spBits = findViewById(R.id.spBits);
        etSeq = findViewById(R.id.etSeq);
        etBw = findViewById(R.id.etBw);

        spModel.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, MODELS));
        spBits.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, BITS));

        tvDevice.setText(deviceInfo());

        // 方便截图/复现：允许用 intent extra 预选模型、位宽和上下文
        android.content.Intent it = getIntent();
        if (it != null) {
            int mi = it.getIntExtra("model", -1);
            int bi = it.getIntExtra("bits", -1);
            int seq = it.getIntExtra("seq", -1);
            if (mi >= 0 && mi < MODELS.length) spModel.setSelection(mi);
            if (bi >= 0 && bi < BITS_VALUE.length) spBits.setSelection(bi);
            if (seq > 0) etSeq.setText(String.valueOf(seq));
        }

        Button btn = findViewById(R.id.btnCalc);
        btn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                tvResult.setText(compute());
            }
        });

        tvResult.setText(compute());
    }

    private String deviceInfo() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return "device : " + Build.MANUFACTURER + " " + Build.MODEL + "\n"
                + "android: " + Build.VERSION.RELEASE + " (API " + Build.VERSION.SDK_INT + ")\n"
                + "abi    : " + TextUtils.join(",", Build.SUPPORTED_ABIS) + "\n"
                + String.format(Locale.US, "mem    : total %.2f GiB / avail %.2f GiB",
                mi.totalMem / GIB, mi.availMem / GIB);
    }

    private int parseInt(EditText et, int fallback) {
        try {
            return Integer.parseInt(et.getText().toString().trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private double parseDouble(EditText et, double fallback) {
        try {
            return Double.parseDouble(et.getText().toString().trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private String compute() {
        Model m = MODELS[spModel.getSelectedItemPosition()];
        int bits = BITS_VALUE[spBits.getSelectedItemPosition()];
        int seq = Math.max(1, parseInt(etSeq, 2048));
        double bw = Math.max(0.1, parseDouble(etBw, 68.0));

        double bytesPerParam = bits / 8.0;

        // 权重：逐层参数 + 词表嵌入，与 Python 侧 total_params() 一致
        long params = m.totalParams();
        double weights = params * bytesPerParam;
        double kv = 2.0 * m.kvHeads * m.headDim() * bytesPerParam * m.layers * seq;
        double act = seq * m.hidden * bytesPerParam * 4.0;   // 4x buffer 系数，同 Python
        double runtime = RUNTIME_GIB * GIB;
        double total = weights + kv + act + runtime;

        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        double avail = mi.availMem;

        double tokPerSec = bw * 1e9 / weights;              // decode: 每 token 读一遍权重
        double kvPerToken = 2.0 * m.kvHeads * m.headDim() * bytesPerParam * m.layers;

        StringBuilder sb = new StringBuilder();
        sb.append("model  : ").append(m.name).append('\n');
        sb.append(String.format(Locale.US, "params : %.2f B  @ %d bit%n", params / 1e9, bits));
        sb.append("----------------------------------\n");
        sb.append(String.format(Locale.US, "weights  %8.2f GiB%n", weights / GIB));
        sb.append(String.format(Locale.US, "kv cache %8.2f GiB  (seq=%d)%n", kv / GIB, seq));
        sb.append(String.format(Locale.US, "activ.   %8.2f GiB  (4x buf)%n", act / GIB));
        sb.append(String.format(Locale.US, "runtime  %8.2f GiB%n", runtime / GIB));
        sb.append(String.format(Locale.US, "total    %8.2f GiB%n", total / GIB));
        sb.append("----------------------------------\n");
        sb.append(String.format(Locale.US, "device   %8.2f GiB avail%n", avail / GIB));
        sb.append(total <= avail
                ? "verdict: 能装下，余量 " + String.format(Locale.US, "%.2f GiB", (avail - total) / GIB)
                : "verdict: 装不下，还差 " + String.format(Locale.US, "%.2f GiB", (total - avail) / GIB));
        sb.append('\n');
        sb.append("----------------------------------\n");
        sb.append(String.format(Locale.US, "kv/token %8.2f MiB%n", kvPerToken / 1024 / 1024));
        sb.append(String.format(Locale.US, "bw       %8.1f GB/s%n", bw));
        sb.append(String.format(Locale.US, "decode上限 %6.2f tok/s%n", tokPerSec));
        sb.append(String.format(Locale.US, "×50%%效率  %6.2f tok/s%n", tokPerSec * 0.5));
        sb.append("\n注：decode 上限 = 带宽 / 权重字节，\n假设每 token 必须把全部权重读一遍。");
        return sb.toString();
    }
}
