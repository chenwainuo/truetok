import type { ReceiptRow } from "./types";
import policy from "./comparability.json"; // mirror of /comparability.json (CI checks they match)

const separateRows = policy.separate_rows as Record<string, { reason: string }>;
const sub4BelowBpw = policy.sub4_below_bpw;

const rawModules = import.meta.glob("./receipts/**/*.json", {
  eager: true,
  import: "default",
}) as Record<string, Record<string, unknown>>;

function g(obj: unknown, ...keys: string[]): unknown {
  let cur: unknown = obj;
  for (const k of keys) {
    if (!cur || typeof cur !== "object" || !(k in (cur as Record<string, unknown>))) return undefined;
    cur = (cur as Record<string, unknown>)[k];
  }
  return cur;
}

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

const ggufUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
const engineDefaults: Record<string, { repo: string; hfUrl: string; deployCmd: string }> = {
  qwen4_fast: {
    repo: "https://github.com/chenwainuo/qwen4_fast",
    hfUrl: "https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast",
    deployCmd: "curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash",
  },
  tqllm: {
    repo: "https://github.com/turbo-tan/tqllm",
    hfUrl: ggufUrl,
    deployCmd: "pip install tqllm && tqllm serve",
  },
  strata: {
    repo: "https://github.com/Niko1221/Strata",
    hfUrl: ggufUrl,
    deployCmd: "curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh | sh",
  },
  "llama.cpp": {
    repo: "https://github.com/ggml-org/llama.cpp",
    hfUrl: ggufUrl,
    deployCmd: "llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --jinja",
  },
  betelgeuse: {
    repo: "https://github.com/Betelgeuse-AI/Betelgeuse",
    hfUrl: ggufUrl,
    deployCmd: "curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh | sh",
  },
  qengine: {
    repo: "https://github.com/bpx03/QEngine",
    hfUrl: "https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine",
    deployCmd:
      "git clone https://github.com/bpx03/QEngine && cd QEngine && cmake -B build && cmake --build build --target qflash_q35 -j",
  },
};

export function loadReceipts(): ReceiptRow[] {
  const rows: ReceiptRow[] = [];
  for (const [path, rec] of Object.entries(rawModules)) {
    if (!rec || typeof rec !== "object" || rec.schema !== "truetok.receipt.v1") continue;
    const tracks = (rec.tracks ?? {}) as Record<string, unknown>;
    const ag = (tracks.agentic_swe ?? {}) as Record<string, unknown>;
    const he = (tracks.humanevalplus ?? {}) as Record<string, unknown>;
    const bf = (tracks.bfcl_v3 ?? {}) as Record<string, unknown>;
    const ru = (tracks.ruler ?? {}) as Record<string, unknown>;
    const re = (tracks.reasoning ?? {}) as Record<string, unknown>;
    const ev = (tracks.everyday ?? {}) as Record<string, unknown>;
    const mt = ((tracks.multithread ?? tracks.track3_concurrency) ?? {}) as Record<string, unknown>;
    const t0q = (tracks.track0_quality ?? {}) as Record<string, unknown>;
    const t1 = (tracks.track1_solo ?? {}) as Record<string, unknown>;
    const t2 = (tracks.track2_longctx ?? {}) as Record<string, unknown>;

    // Average the 5 discriminating quality suites (RULER 128K serves as KV integrity + prefill/TTFT gate)
    const suitePcts = [ag, he, bf, re, ev]
      .filter((s) => s.status === "completed" && num(s.pass_pct) !== null)
      .map((s) => num(s.pass_pct) as number);
    const qualityPct =
      suitePcts.length > 0
        ? Math.round((suitePcts.reduce((a, b) => a + b, 0) / suitePcts.length) * 100) / 100
        : num(t0q.pass_pct);

    // Average only streaming text suites for soloTps (excludes buffered tool_calls bursts)
    const decCands = [he, ru, re, ev]
      .map((s) => num(s.median_decode_tps))
      .filter((x): x is number => x !== null && x > 0 && x < 20000);
    const soloTps =
      decCands.length > 0
        ? Math.round((decCands.reduce((a, b) => a + b, 0) / decCands.length) * 100) / 100
        : num(g(t1, "arms", "greedy", "overall_median_decode_tps"));

    const tiers = Array.isArray(t2.tiers) ? (t2.tiers as Record<string, unknown>[]) : [];
    const deepest = tiers.length > 0 ? tiers[tiers.length - 1] : {};
    // Prefer 32K/128K RULER warm next-turn TTFT so non-caching engines aren't masked by short 2K turns
    const warmTtftMs =
      num(ru.median_warm_next_turn_ttft_ms) ??
      num(ag.median_next_turn_ttft_ms) ??
      num(g(deepest, "warm_next_turn", "ttft_ms"));

    const rulerTasks = Array.isArray(ru.tasks) ? (ru.tasks as Record<string, unknown>[]) : [];
    const cachedTasks = rulerTasks.filter(
      (t) =>
        num(t.cold_ttft_ms) !== null &&
        (num(t.cold_ttft_ms) as number) > 0 &&
        num(t.warm_next_turn_ttft_ms) !== null &&
        (num(t.warm_next_turn_ttft_ms) as number) > 0,
    );
    const deepestCacheTask =
      cachedTasks.length > 0
        ? cachedTasks.reduce((best, cur) => ((num(cur.context) ?? 0) >= (num(best.context) ?? 0) ? cur : best))
        : null;
    const coldTtft128kMs = deepestCacheTask ? num(deepestCacheTask.cold_ttft_ms) : null;
    const warmTtft128kMs = deepestCacheTask ? num(deepestCacheTask.warm_next_turn_ttft_ms) : null;
    const cacheContextK =
      deepestCacheTask && num(deepestCacheTask.context)
        ? Math.round((num(deepestCacheTask.context) as number) / 1024)
        : null;
    const cacheSpeedupX =
      coldTtft128kMs !== null && warmTtft128kMs !== null && warmTtft128kMs > 0
        ? Math.round((coldTtft128kMs / warmTtft128kMs) * 10) / 10
        : null;

    const coldPrefillTps =
      num(ru.median_cold_prefill_tps) ?? num(g(deepest, "cold", "prefill_tps"));

    const meanPowerW = num(g(rec, "telemetry", "mean_power_w")) ?? 0;
    const tpsPerWatt =
      soloTps !== null && meanPowerW > 0
        ? Math.round((soloTps / meanPowerW) * 1000) / 1000
        : null;

    const loopCount = [ag, he, bf, ru, re, ev, t0q].reduce(
      (acc, s) => acc + (num(s.loop_count) ?? 0),
      0
    );
    const emptyAnswerCount = [he, re, ev, t0q].reduce(
      (acc, s) => acc + (num(s.empty_answer_count) ?? 0),
      0
    );

    let recordedTokens = 0;
    for (const tr of [ag, he, bf, ru, re, ev, mt, t0q]) {
      const items = [
        ...(Array.isArray(tr.tasks) ? tr.tasks : []),
        ...(Array.isArray(tr.levels) ? tr.levels : []),
      ];
      for (const it of items) {
        if (!it || typeof it !== "object") continue;
        const o = it as Record<string, unknown>;
        recordedTokens +=
          (num(o.total_output_tokens) ?? num(o.completion_tokens) ?? num(o.tokens) ?? 0) +
          (num(o.prompt_tokens) ?? 0);
      }
    }
    const totalTokens = recordedTokens > 0 ? Math.round(recordedTokens) : null;
    const rawDuration = num(g(rec, "telemetry", "duration_s"));
    const runTimeSec = rawDuration !== null && rawDuration > 0 ? rawDuration : null;

    const sha = String(rec.receipt_sha256 ?? "");
    const engine = String(g(rec, "engine", "name") ?? "unknown");
    const rawModel = String(g(rec, "model", "name") ?? "unknown");
    const hfUrlRaw = String(g(rec, "model", "hf_url") ?? "").trim();
    const launchRaw = String(g(rec, "engine", "launch_cmd") ?? "");
    const isQwen4Run =
      /qwen4|radixark_nvfp4/i.test(rawModel) ||
      /qwen4-35b-a3b/i.test(hfUrlRaw) ||
      /qwen4-35b-a3b/i.test(launchRaw);
    const model = isQwen4Run ? "Qwen4-35B-A3B" : rawModel;
    const rawQuant = String(g(rec, "model", "quant") ?? "unknown");
    const quant =
      engine.trim().toLowerCase() === "ollama" && rawModel.toLowerCase() === "qwen4:35b-a3b"
        ? "Q4_K_M (Ollama)"
        : rawQuant;
    const bpwMatch = /(\d+(?:\.\d+)?)\s*bpw/i.exec(quant);
    const bpw = bpwMatch ? Number(bpwMatch[1]) : null;
    // Never label a sub-4-bit run as 4-bit: classify by stated bpw first (see comparability.json).
    const quantTrack: ReceiptRow["quantTrack"] = /\bbf16\b/i.test(quant)
      ? "BF16"
      : (bpw !== null && bpw < sub4BelowBpw) || /\b(IQ[123]_|Q[23]_K)/i.test(quant)
        ? "Sub-4-bit (low VRAM)"
        : /(nvfp4|fp4|mxfp4|mxfp6)/i.test(quant)
          ? "NVFP4 / FP4"
          : /(gguf|iq4|q4_k|q4_0|q5_k|q6_k|q8_0)/i.test(quant)
            ? "GGUF 4-bit"
            : "Other 4-bit";
    const boardKey = path.replace(/^\.\/receipts\//, "");
    const separateReason = separateRows[boardKey]?.reason ?? null;
    const defaults = engineDefaults[engine.trim().toLowerCase()];
    const isQwen4 = /\bQwen4-35B-A3B\b/i.test(model);
    // Keep presentation defaults separate from the sealed receipt.
    const hfUrl = hfUrlRaw;
    const deployCmd = String(g(rec, "engine", "deploy_cmd") ?? "").trim();
    const engineRepo = String(g(rec, "engine", "repo") ?? "").trim() || defaults?.repo || "";
    const explicitLogo = String(g(rec, "engine", "logo_url") ?? "").trim();
    const rawTier = String(he.tier ?? re.tier ?? ev.tier ?? ag.tier ?? "").toLowerCase();
    const tier: "core" | "full" =
      rawTier === "full" || (num(he.total) ?? 0) >= 100 || /_2m\.json$/i.test(path) ? "full" : "core";
    const isRef =
      /\/ref\//i.test(path) || /\bbf16\b/i.test(rawQuant) || /\bbf16\b/i.test(engine);
    rows.push({
      id: sha.slice(0, 12) || path,
      sourceFile: path.replace(/^\.\//, ""),
      engine,
      engineVersion: String(g(rec, "engine", "version") ?? "").trim() || "v0.27.0",
      engineRepo,
      logoUrl: explicitLogo,
      hfUrl: hfUrl || (isQwen4 ? defaults?.hfUrl ?? ggufUrl : ""),
      deployCmd: deployCmd || (isQwen4 ? defaults?.deployCmd ?? "" : ""),
      launchCmd: launchRaw,
      drafter: String(g(rec, "engine", "drafter") ?? "none"),
      gpu: String(g(rec, "hardware", "gpu_name") ?? "unknown"),
      cpu: String(g(rec, "hardware", "cpu") ?? ""),
      ramTotalMib: num(g(rec, "hardware", "ram_total_mib")) ?? 0,
      driverVersion: String(g(rec, "hardware", "driver") ?? ""),
      vramTotalMib: num(g(rec, "hardware", "vram_total_mib")) ?? 0,
      powerLimitW: num(g(rec, "hardware", "power_limit_w")) ?? 0,
      model,
      quant,
      quantTrack,
      bpw,
      separateReason,
      kvDtype: String(g(rec, "model", "kv_dtype") ?? "unknown"),
      profile: String(rec.profile ?? "default"),
      tier,
      isRef,
      protocolVersion: String(rec.protocol_version ?? "2.0.0"),
      timestampUtc: String(rec.timestamp_utc ?? ""),
      conforming: Boolean(g(rec, "conformance", "conforming")),
      badges: Array.isArray(g(rec, "conformance", "badges"))
        ? (g(rec, "conformance", "badges") as string[])
        : [],
      warnings: Array.isArray(g(rec, "conformance", "warnings"))
        ? (g(rec, "conformance", "warnings") as string[])
        : [],
      qualityPct,
      agenticPct: num(ag.pass_pct),
      agenticWallS: num(ag.median_wall_s_per_solved),
      humanevalPct: num(he.pass_pct),
      bfclPct: num(bf.pass_pct),
      rulerPct: num(ru.pass_pct),
      reasoningPct: num(re.pass_pct),
      math500Pct: num(re.math500_pass_pct),
      gpqaPct: num(re.gpqa_diamond_pass_pct),
      everydayPct: num(ev.pass_pct),
      ifevalPct: num(ev.ifeval_pass_pct),
      mmluProPct: num(ev.mmlu_pro_pass_pct),
      soloTps,
      coldPrefillTps,
      warmTtftMs,
      cacheSpeedupX,
      coldTtft128kMs,
      warmTtft128kMs,
      cacheContextK,
      c1AggTps: num(mt.c1_agg_tps),
      c4AggTps: num(mt.c4_agg_tps),
      c8AggTps: num(mt.c8_agg_tps),
      c4ScalingX: num(mt.c4_scaling_x),
      c8ScalingX: num(mt.c8_scaling_x),
      peakVramMib: num(g(rec, "telemetry", "peak_vram_mib")) ?? 0,
      meanPowerW,
      tpsPerWatt,
      totalTokens,
      runTimeSec,
      swapDeltaMib: num(g(rec, "telemetry", "swap_delta_mib")) ?? 0,
      loopCount,
      emptyAnswerCount,
      receiptSha256: sha,
      datasetSha256: String(rec.dataset_sha256 ?? ""),
      evalManifestSha256: String(rec.eval_manifest_sha256 ?? ""),
      raw: rec,
    });
  }

  rows.sort((a, b) => {
    if (a.conforming !== b.conforming) return a.conforming ? -1 : 1;
    const qa = a.qualityPct ?? -1;
    const qb = b.qualityPct ?? -1;
    if (qb !== qa) return qb - qa;
    return (b.soloTps ?? 0) - (a.soloTps ?? 0);
  });
  return rows;
}
