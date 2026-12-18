import { useEffect, useMemo, useState } from "react";
import type { ReceiptRow } from "../types";
import { Leaderboard } from "./Leaderboard";
import { ParetoChart } from "./ParetoChart";
import { suites } from "./Methodology";
import { Icon, repo, siteUrl, xIntentUrl } from "./UI";

interface Props {
  rows: ReceiptRow[];
  inspect: (target: ReceiptRow | "submit" | "run") => void;
  light: boolean;
  toggleTheme: () => void;
  cardMode?: boolean;
}

function gpuSlug(name: string) {
  if (/5090/i.test(name)) return "5090";
  if (/3090/i.test(name)) return "3090";
  if (/4090/i.test(name)) return "4090";
  return name.toLowerCase().replace(/[^a-z0-9]+/g, "-");
}

function buildBoardTweet(
  gpuName: string,
  rows: ReceiptRow[],
  tier: "core" | "full",
  bf16Ref: ReceiptRow | null,
) {
  const shortGpu = gpuName.replace(/^NVIDIA (GeForce )?/, "");
  const top = rows.slice(0, 3);
  const fastest = [...rows].sort((a, b) => (b.soloTps ?? 0) - (a.soloTps ?? 0))[0];
  const lines = top.map(
    (r, i) =>
      `${i + 1}. ${r.engine} — ${(r.qualityPct ?? 0).toFixed(1)}% Q · ${Math.round(r.soloTps ?? 0)} tok/s`,
  );
  if (fastest && !top.includes(fastest)) {
    lines.push(
      `Fastest: ${fastest.engine} — ${Math.round(fastest.soloTps ?? 0)} tok/s (${(fastest.qualityPct ?? 0).toFixed(1)}% Q)`,
    );
  }
  if (bf16Ref?.qualityPct != null) {
    lines.push(`Official BF16 anchor: ${bf16Ref.qualityPct.toFixed(1)}% Q`);
  }
  const tierLabel = tier === "full" ? "2M-token Deep" : "385K Standard";
  const text = `${shortGpu} local LLM kernel benchmarks (Qwen4-35B-A3B · ${rows.length} engines · ${tierLabel}):\n\n${lines.join("\n")}\n\nFull board & SHA-256 receipts:`;
  const url = `${siteUrl}/?gpu=${gpuSlug(gpuName)}${tier === "full" ? "&tier=2m" : ""}`;
  return xIntentUrl(text, url);
}

function shortCpuLabel(cpu: string) {
  return cpu
    .replace(/\(R\)|\(TM\)|Processor|CPU|@.*$/gi, "")
    .replace(/\b\d+-Core\b/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

const QUANT_TRACKS: Array<"all" | ReceiptRow["quantTrack"]> = [
  "all",
  "NVFP4 / FP4",
  "GGUF 4-bit",
  "Other 4-bit",
  "Sub-4-bit (low VRAM)",
];

function Header({
  rows,
  allRows,
  inspect,
  light,
  toggleTheme,
  gpus,
  gpu,
  chooseGpu,
  tier,
  setTier,
  hasFull,
  hasCore,
  bf16Ref,
}: Props & {
  allRows: ReceiptRow[];
  gpus: string[];
  gpu: string;
  chooseGpu: (gpu: string) => void;
  tier: "core" | "full";
  setTier: (t: "core" | "full") => void;
  hasFull: boolean;
  hasCore: boolean;
  bf16Ref: ReceiptRow | null;
}) {
  const scopeSource = rows.length ? rows : allRows;
  const uniqueModels = [...new Set(scopeSource.map((r) => r.model))];
  const uniqueQuants = [...new Set(scopeSource.map((r) => r.quant))];
  const hasSub4 = scopeSource.some((r) => r.quantTrack === "Sub-4-bit (low VRAM)");
  const quantLabel =
    uniqueQuants.length > 3
      ? `${hasSub4 ? "Mixed bit-widths" : "4-bit native"} (${uniqueQuants.length} formats)`
      : uniqueQuants.join(" / ");
  const rigKeys = [
    ...new Set(
      scopeSource
        .filter((r) => r.powerLimitW > 0 && r.driverVersion)
        .map((r) => `${r.cpu}|${Math.round(r.powerLimitW)}|${r.driverVersion}`),
    ),
  ];
  const isLockedRig = scopeSource.length > 0 && rigKeys.length === 1;
  const lockedSample = isLockedRig ? scopeSource[0] : null;
  const lockedLabel = lockedSample
    ? `${Math.round(lockedSample.powerLimitW)}W · Driver ${lockedSample.driverVersion.split(".").slice(0, 2).join(".")}`
    : "";
  const lockedTitle = lockedSample
    ? `Single locked host for all ${scopeSource.length} runs: ${shortCpuLabel(lockedSample.cpu)} · ${Math.round(lockedSample.ramTotalMib / 1024)} GiB RAM · ${Math.round(lockedSample.powerLimitW)}W power cap · NVIDIA driver ${lockedSample.driverVersion}`
    : "";
  const shareUrl = buildBoardTweet(gpu, scopeSource, tier, bf16Ref);
  return (
    <header>
      <div className="topbar">
        <a href="#top" className="brand">
          <svg viewBox="0 0 36 32" width="29" height="26" aria-hidden="true" fill="currentColor">
            <path d="M7 2h29l-3.6 6.4H3.4zM11.5 11H19L8.5 30H1zM22.4 11H30L19.5 30H12z" />
          </svg>
          truetok
        </a>
        <h1>Local LLM kernel benchmarks</h1>
        <div className="tools">
          <a className="iconBtn" href={repo} target="_blank" rel="noreferrer" aria-label="GitHub">
            <Icon name="github" size={19} />
          </a>
          <button className="iconBtn" aria-label={light ? "Dark mode" : "Light mode"} onClick={toggleTheme}>
            <Icon name={light ? "moon" : "sun"} size={19} />
          </button>
          <a
            className="btn shareX"
            href={shareUrl}
            target="_blank"
            rel="noreferrer"
            aria-label="Post on X"
            title="Share this leaderboard on X"
          >
            <Icon name="x" size={15} />
            <span>Post on X</span>
          </a>
          <button
            className="btn run"
            aria-label="Run locally"
            title="Run locally"
            onClick={() => inspect("run")}
          >
            <Icon name="terminal" size={16} />
            <span>Run locally</span>
          </button>
          <button className="btn primary" onClick={() => inspect("submit")}>
            <Icon name="plus" size={16} />
            Submit a kernel
          </button>
        </div>
      </div>
      <section className="rig" aria-label="Benchmark scope">
        <div role="tablist" aria-label="Target GPU" className="gpuBar">
          {gpus.map((name) => {
            const matched = allRows.filter((r) => r.gpu === name);
            const count = matched.length;
            const vramGb = matched[0]?.vramTotalMib
              ? Math.round(matched[0].vramTotalMib / 1024)
              : name.includes("5090")
                ? 32
                : name.includes("3090") || name.includes("4090")
                  ? 24
                  : null;
            const vendor = name.match(/^NVIDIA (GeForce )?/)?.[0].trim();
            return (
              <button
                key={name}
                role="tab"
                aria-selected={gpu === name}
                className={`gpuTab${count === 0 ? " queued" : ""}`}
                title={name}
                onClick={() => chooseGpu(name)}
              >
                <span className="led" aria-hidden="true" />
                <span className="gpuName">
                  {vendor && <small>{vendor}</small>}
                  <strong>{name.replace(/^NVIDIA (GeForce )?/, "")}</strong>
                </span>
                <span className="gpuMeta">
                  {vramGb && <b>{vramGb} GB</b>}
                  <span>{count > 0 ? `${count} engine${count === 1 ? "" : "s"}` : "Queued"}</span>
                </span>
              </button>
            );
          })}
        </div>
        <div className="scope">
          {scopeSource.length > 0 && (
            <>
              <span className="field">
                <small>Model</small>
                <b>{uniqueModels.join(" / ")}</b>
              </span>
              {isLockedRig ? (
                <span className="field" title={lockedTitle}>
                  <small>Locked single host</small>
                  <b>{lockedLabel}</b>
                </span>
              ) : (
                <span className="field" title={uniqueQuants.join(" · ")}>
                  <small>Quant</small>
                  <b>{quantLabel}</b>
                </span>
              )}
            </>
          )}
          {hasFull && hasCore ? (
            <div className="field tierField" role="group" aria-label="Benchmark tier">
              <small>Suite depth</small>
              <div className="tierSwitch">
                <button
                  type="button"
                  aria-pressed={tier === "full"}
                  onClick={() => setTier("full")}
                  title="Full 7-suite Deep pass (~2M tokens)"
                >
                  Deep · 2M
                </button>
                <button
                  type="button"
                  aria-pressed={tier === "core"}
                  onClick={() => setTier("core")}
                  title="Standard 7-suite pass (~385K tokens)"
                >
                  Std · 385K
                </button>
              </div>
            </div>
          ) : (
            <a className="field methodLink" href="#methodology">
              <small>Protocol</small>
              <b>
                {suites.length} suites <span aria-hidden="true">↓</span>
              </b>
            </a>
          )}
        </div>
      </section>
    </header>
  );
}

export function Dashboard(props: Props) {
  const { rows, inspect } = props;
  const engineAll = useMemo(() => rows.filter((r) => !r.isRef), [rows]);
  const refAll = useMemo(() => rows.filter((r) => r.isRef), [rows]);
  const hasFull = useMemo(() => engineAll.some((r) => r.tier === "full"), [engineAll]);
  const hasCore = useMemo(() => engineAll.some((r) => r.tier === "core"), [engineAll]);
  const fullReadyDefault = useMemo(() => {
    const f5090 = engineAll.filter((r) => r.tier === "full" && /5090/i.test(r.gpu)).length;
    const f3090 = engineAll.filter((r) => r.tier === "full" && /3090/i.test(r.gpu)).length;
    return f5090 >= 6 && f3090 >= 4;
  }, [engineAll]);
  const [tier, setTier] = useState<"core" | "full">(() => {
    if (typeof window !== "undefined") {
      const param = (new URLSearchParams(window.location.search).get("tier") ?? "").toLowerCase();
      if (param === "2m" || param === "full") return hasFull ? "full" : "core";
      if (param === "385k" || param === "core") return hasCore ? "core" : "full";
    }
    return fullReadyDefault ? "full" : "core";
  });
  const tierEngineRows = useMemo(() => engineAll.filter((r) => r.tier === tier), [engineAll, tier]);
  const bf16Ref = useMemo(
    () => refAll.find((r) => r.tier === tier) ?? null,
    [refAll, tier],
  );
  const datasets = [...new Set(tierEngineRows.map((r) => r.datasetSha256))];
  const [dataset, setDataset] = useState(datasets[0] ?? "");
  const activeDataset = datasets.includes(dataset) ? dataset : (datasets[0] ?? "");
  const [query, setQuery] = useState("");
  const [quantTrack, setQuantTrack] = useState<"all" | ReceiptRow["quantTrack"]>("all");
  const [only, setOnly] = useState(false);
  const [hover, highlight] = useState<ReceiptRow | null>(null);
  const [selection, setSelection] = useState<ReceiptRow | null>(null);
  const [pins, setPins] = useState<ReceiptRow[]>([]);
  const runs = useMemo(
    () => tierEngineRows.filter((r) => !activeDataset || r.datasetSha256 === activeDataset),
    [tierEngineRows, activeDataset],
  );
  const gpus = useMemo(() => {
    const raw = [...new Set(["NVIDIA GeForce RTX 5090", ...runs.map((r) => r.gpu)])];
    return raw.filter((g) => runs.some((r) => r.gpu === g) || g.includes("5090"));
  }, [runs]);
  const [gpuFilter, setGpu] = useState(() => {
    if (typeof window === "undefined") return "";
    const param = new URLSearchParams(window.location.search).get("gpu") ?? "";
    if (!param) return "";
    return gpus.find((g) => gpuSlug(g) === param.toLowerCase() || g.toLowerCase().includes(param.toLowerCase())) ?? "";
  });
  const gpu = gpus.includes(gpuFilter) ? gpuFilter : gpus[0];
  useEffect(() => {
    if (typeof window === "undefined" || !gpu) return;
    const url = new URL(window.location.href);
    url.searchParams.set("gpu", gpuSlug(gpu));
    if (hasFull && hasCore) {
      url.searchParams.set("tier", tier === "full" ? "2m" : "385k");
    } else {
      url.searchParams.delete("tier");
    }
    window.history.replaceState(null, "", url.toString());
  }, [gpu, tier, hasFull, hasCore]);
  const scoped = useMemo(() => runs.filter((r) => r.gpu === gpu), [runs, gpu]);
  const availableQuantTracks = useMemo(() => {
    const present = new Set(scoped.map((r) => r.quantTrack));
    return QUANT_TRACKS.filter((t) => t === "all" || present.has(t));
  }, [scoped]);
  const activeQuantTrack = availableQuantTracks.includes(quantTrack) ? quantTrack : "all";
  const separateRows = useMemo(() => scoped.filter((r) => r.separateReason), [scoped]);
  const filtered = useMemo(
    () =>
      scoped.filter(
        (r) =>
          // "All quants" shows only like-for-like rows; runs declared separate in
          // comparability.json (e.g. sub-4-bit builds) appear only under their own track.
          (activeQuantTrack === "all" ? !r.separateReason : r.quantTrack === activeQuantTrack) &&
          (!only || r.conforming) &&
          [
            r.engine,
            r.engineVersion,
            r.gpu,
            r.model,
            r.quant,
            r.quantTrack,
            r.kvDtype,
            r.drafter,
            r.profile,
            r.receiptSha256,
            ...r.badges,
          ]
            .join(" ")
            .toLowerCase()
            .includes(query.trim().toLowerCase()),
      ),
    [scoped, activeQuantTrack, only, query],
  );
  const selected = null;
  const select = (row: ReceiptRow) => inspect(row);
  const active = hover && filtered.includes(hover) ? hover : null;
  const charts = { rows: filtered, selected, select, active, highlight };
  function chooseGpu(name: string) {
    if (name === gpu) return;
    setGpu(name);
    setQuantTrack("all");
    setPins([]);
    setSelection(null);
    highlight(null);
  }
  function reset() {
    setQuery("");
    setQuantTrack("all");
    setOnly(false);
  }
  const filters = (
    <div className="filters">
      {availableQuantTracks.length > 2 && (
        <div className="tierSwitch quantSwitch" role="group" aria-label="Filter by quantization format">
          {availableQuantTracks.map((t) => (
            <button
              key={t}
              type="button"
              aria-pressed={activeQuantTrack === t}
              onClick={() => setQuantTrack(t)}
            >
              {t === "all" ? (separateRows.length ? "Like-for-like" : "All quants") : t}
            </button>
          ))}
        </div>
      )}
      {activeQuantTrack === "all" && separateRows.length > 0 && (
        <small
          className="separateNote"
          title={separateRows.map((r) => `${r.engine} (${r.quant}): ${r.separateReason}`).join("\n")}
        >
          {separateRows.length} run{separateRows.length > 1 ? "s" : ""} at a different bit-width (
          {separateRows.map((r) => r.engine).join(", ")}) not ranked here; see their own quant tab.
        </small>
      )}
      <label className="search">
        <Icon name="search" size={16} />
        <input
          type="search"
          placeholder="Search engines…"
          aria-label="Filter receipts"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </label>
      <label className="only">
        <input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} /> Conforming only
      </label>
    </div>
  );
  return (
    <>
      {!props.cardMode && (
        <Header
          {...props}
          rows={scoped}
          allRows={runs}
          gpus={gpus}
          gpu={gpu}
          chooseGpu={chooseGpu}
          tier={tier}
          setTier={(t) => {
            setTier(t);
            setPins([]);
            setSelection(null);
            highlight(null);
          }}
          hasFull={hasFull}
          hasCore={hasCore}
          bf16Ref={bf16Ref}
        />
      )}
      {!props.cardMode && datasets.length > 1 && (
        <label className="dataset">
          Dataset SHA-256
          <select
            value={activeDataset}
            onChange={(e) => {
              setDataset(e.target.value);
              setPins([]);
              setGpu("");
              setSelection(null);
              reset();
            }}
          >
            {datasets.map((d) => (
              <option value={d} key={d}>
                {d || "Missing digest"}
              </option>
            ))}
          </select>
        </label>
      )}
      {scoped.length ? (
        <>
          <ParetoChart {...charts} gpu={gpu} cardMode={props.cardMode} bf16Ref={bf16Ref} tier={tier} />
          {!props.cardMode && (
            <Leaderboard
              {...charts}
              inspect={inspect}
              pins={pins}
              setPins={setPins}
              filters={filters}
              reset={reset}
              bf16Ref={bf16Ref}
              tier={tier}
            />
          )}
        </>
      ) : (
        <div className="panel queuedState">
          <span className="eyebrow">Next on the bench</span>
          <h3>{gpu.replace(/^NVIDIA (GeForce )?/, "")} results queued</h3>
          <p>10-engine Blackwell sweep is next up on this exact 7-suite protocol.</p>
          <div className="actions">
            {gpus[0] && gpus[0] !== gpu && (
              <button className="btn" onClick={() => chooseGpu(gpus[0])}>
                View {gpus[0].replace(/^NVIDIA (GeForce )?/, "")}
              </button>
            )}
            <button className="btn primary" onClick={() => inspect("submit")}>
              Submit a kernel
            </button>
          </div>
        </div>
      )}
    </>
  );
}
