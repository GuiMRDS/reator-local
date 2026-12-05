import { access } from "node:fs/promises";
import path from "node:path";
import { GgufFormatError, readGgufHeader, type GgufHeader, type GgufValue } from "./reader.ts";

/** Bytes of one group of tensors. */
export interface TensorGroups {
  /** Attention weights and norms (`attn_*`). */
  attention: number;
  /** MoE expert weights (`*_exps`): what `--n-cpu-moe` moves to the CPU. */
  experts: number;
  /** Everything else in the FFN: dense FFN, shared experts, the router. */
  denseFfn: number;
  /** Anything else inside a layer (norms, SSM state…). */
  other: number;
}

export interface GgufSummary {
  /** The files read: one, or every part of a split model in order. */
  files: string[];
  architecture: string;
  name: string | null;
  /** Parameters counted from the tensor shapes. */
  parameters: number;
  layers: number;
  contextLength: number | null;
  embeddingLength: number | null;
  attention: {
    heads: number | null;
    /** KV heads of each layer; 0 for layers without a KV cache (recurrent/hybrid models). */
    kvHeadsPerLayer: number[];
    keyLength: number | null;
    valueLength: number | null;
    slidingWindow: number | null;
  };
  moe: {
    experts: number | null;
    activeExperts: number | null;
    sharedExperts: number | null;
  } | null;
  /** The file type ("Q4_K_M"), or the type with the most bytes when the file doesn't say. */
  quantization: string | null;
  bytes: TensorGroups & { embeddings: number; output: number; total: number };
  /** Per repeating layer (`blk.N.*`), index N. */
  layerBytes: TensorGroups[];
}

const SPLIT = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;

/** The parts of a split model, given any of them; null for a single-file model. */
export function splitParts(file: string): string[] | null {
  const m = SPLIT.exec(path.basename(file));
  if (!m) return null;
  const count = Number(m[3]);
  const dir = path.dirname(file);
  const width = m[2]!.length;
  return Array.from({ length: count }, (_, i) =>
    path.join(dir, `${m[1]}-${String(i + 1).padStart(width, "0")}-of-${m[3]}.gguf`),
  );
}

export async function readGgufSummary(file: string): Promise<GgufSummary> {
  const files = splitParts(file) ?? [file];
  for (const f of files) {
    try {
      await access(f);
    } catch {
      throw new GgufFormatError(f, "parte do modelo não encontrada");
    }
  }
  const headers: GgufHeader[] = [];
  for (const f of files) headers.push(await readGgufHeader(f));
  return summarize(files, headers);
}

export function summarize(files: string[], headers: GgufHeader[]): GgufSummary {
  const meta = headers[0]!.metadata;
  const arch = str(meta.get("general.architecture"));
  if (!arch) throw new GgufFormatError(files[0]!, "sem general.architecture");
  const k = (key: string) => meta.get(`${arch}.${key}`);

  const layers = num(k("block_count")) ?? 0;
  const heads = numOrFirst(k("attention.head_count"));
  const kvRaw = k("attention.head_count_kv");
  const kvHeadsPerLayer = Array.from({ length: layers }, (_, i) =>
    Array.isArray(kvRaw) ? (num(kvRaw[i]) ?? 0) : (num(kvRaw) ?? heads ?? 0),
  );
  const embeddingLength = num(k("embedding_length"));
  const headDim = heads && embeddingLength ? embeddingLength / heads : null;

  const zero = (): TensorGroups => ({ attention: 0, experts: 0, denseFfn: 0, other: 0 });
  const layerBytes = Array.from({ length: layers }, zero);
  const bytes = { ...zero(), embeddings: 0, output: 0, total: 0 };
  const byType = new Map<number, number>();
  let parameters = 0;

  for (const t of headers.flatMap((h) => h.tensors)) {
    bytes.total += t.sizeBytes;
    parameters += t.dims.reduce((a, b) => a * b, 1);
    byType.set(t.type, (byType.get(t.type) ?? 0) + t.sizeBytes);
    const blk = /^blk\.(\d+)\.(.+)$/.exec(t.name);
    if (!blk) {
      if (t.name.startsWith("token_embd")) bytes.embeddings += t.sizeBytes;
      else if (t.name.startsWith("output")) bytes.output += t.sizeBytes;
      else bytes.other += t.sizeBytes;
      continue;
    }
    const group = layerGroup(blk[2]!);
    bytes[group] += t.sizeBytes;
    const layer = layerBytes[Number(blk[1])];
    if (layer) layer[group] += t.sizeBytes;
  }

  const experts = num(k("expert_count"));
  const isMoe = (experts ?? 0) > 1 || bytes.experts > 0;
  const swa = k("attention.sliding_window");

  return {
    files,
    architecture: arch,
    name: str(meta.get("general.name")),
    parameters,
    layers,
    contextLength: num(k("context_length")),
    embeddingLength,
    attention: {
      heads,
      kvHeadsPerLayer,
      keyLength: num(k("attention.key_length")) ?? headDim,
      valueLength: num(k("attention.value_length")) ?? headDim,
      slidingWindow: num(swa),
    },
    moe: isMoe
      ? {
          experts,
          activeExperts: num(k("expert_used_count")),
          sharedExperts: num(k("expert_shared_count")),
        }
      : null,
    quantization: fileTypeName(num(meta.get("general.file_type"))) ?? dominantType(byType),
    bytes,
    layerBytes,
  };
}

function layerGroup(rest: string): keyof TensorGroups {
  if (/_exps\./.test(rest)) return "experts";
  if (rest.startsWith("attn_")) return "attention";
  if (rest.startsWith("ffn_")) return "denseFfn";
  return "other";
}

function num(v: GgufValue | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function numOrFirst(v: GgufValue | undefined): number | null {
  if (Array.isArray(v)) return Math.max(0, ...v.map((x) => num(x) ?? 0)) || null;
  return num(v);
}

function str(v: GgufValue | undefined): string | null {
  return typeof v === "string" && v.length > 0 ? v : null;
}

/** llama_ftype (`general.file_type`) → the name quantizers use. */
const FILE_TYPES: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  7: "Q8_0",
  8: "Q5_0",
  9: "Q5_1",
  10: "Q2_K",
  11: "Q3_K_S",
  12: "Q3_K_M",
  13: "Q3_K_L",
  14: "Q4_K_S",
  15: "Q4_K_M",
  16: "Q5_K_S",
  17: "Q5_K_M",
  18: "Q6_K",
  19: "IQ2_XXS",
  20: "IQ2_XS",
  21: "Q2_K_S",
  22: "IQ3_XS",
  23: "IQ3_XXS",
  24: "IQ1_S",
  25: "IQ4_NL",
  26: "IQ3_S",
  27: "IQ3_M",
  28: "IQ2_S",
  29: "IQ2_M",
  30: "IQ4_XS",
  31: "IQ1_M",
  32: "BF16",
  36: "TQ1_0",
  37: "TQ2_0",
  38: "MXFP4_MOE",
};

/** ggml_type → name, for files without `general.file_type`. */
const TENSOR_TYPES: Record<number, string> = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  6: "Q5_0",
  7: "Q5_1",
  8: "Q8_0",
  10: "Q2_K",
  11: "Q3_K",
  12: "Q4_K",
  13: "Q5_K",
  14: "Q6_K",
  16: "IQ2_XXS",
  17: "IQ2_XS",
  18: "IQ3_XXS",
  19: "IQ1_S",
  20: "IQ4_NL",
  21: "IQ3_S",
  22: "IQ2_S",
  23: "IQ4_XS",
  29: "IQ1_M",
  30: "BF16",
  34: "TQ1_0",
  35: "TQ2_0",
  39: "MXFP4",
};

function fileTypeName(ft: number | null): string | null {
  return ft === null ? null : (FILE_TYPES[ft] ?? null);
}

function dominantType(byType: Map<number, number>): string | null {
  let best: [number, number] | null = null;
  for (const e of byType) if (!best || e[1] > best[1]) best = e;
  return best ? (TENSOR_TYPES[best[0]] ?? null) : null;
}
