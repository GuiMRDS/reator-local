/**
 * Builds small GGUF files for tests: a real header, and tensor data made of zeros sized from the
 * tensor's shape and type, so the reader's offsets and sizes match what llama.cpp would write.
 */

export type MetaValue =
  | { u32: number }
  | { i32: number }
  | { u64: number }
  | { f32: number }
  | { bool: boolean }
  | { str: string }
  | { arrU32: number[] }
  | { arrI32: number[] }
  | { arrStr: string[] };

export interface TensorSpec {
  name: string;
  dims: number[];
  /** ggml_type id (0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 14 Q6_K). */
  type: number;
}

/** [block size, bytes per block] of the ggml types the tests use. */
const TYPE_LAYOUT: Record<number, [number, number]> = {
  0: [1, 4],
  1: [1, 2],
  8: [32, 34],
  12: [256, 144],
  14: [256, 210],
};

export function tensorBytes(t: TensorSpec): number {
  const layout = TYPE_LAYOUT[t.type];
  if (!layout) throw new Error(`gguf-writer: no layout for type ${t.type}`);
  const n = t.dims.reduce((a, b) => a * b, 1);
  return (n / layout[0]) * layout[1];
}

class Out {
  parts: Buffer[] = [];
  length = 0;
  push(b: Buffer) {
    this.parts.push(b);
    this.length += b.length;
  }
  u32(v: number) {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(v);
    this.push(b);
  }
  i32(v: number) {
    const b = Buffer.alloc(4);
    b.writeInt32LE(v);
    this.push(b);
  }
  u64(v: number) {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(v));
    this.push(b);
  }
  f32(v: number) {
    const b = Buffer.alloc(4);
    b.writeFloatLE(v);
    this.push(b);
  }
  str(s: string) {
    const b = Buffer.from(s, "utf8");
    this.u64(b.length);
    this.push(b);
  }
}

export interface GgufSpec {
  version?: number;
  metadata: Record<string, MetaValue>;
  tensors: TensorSpec[];
  alignment?: number;
}

export function buildGguf(spec: GgufSpec): Buffer {
  const o = new Out();
  o.push(Buffer.from("GGUF", "ascii"));
  o.u32(spec.version ?? 3);
  o.u64(spec.tensors.length);
  o.u64(Object.keys(spec.metadata).length);
  for (const [key, v] of Object.entries(spec.metadata)) {
    o.str(key);
    if ("u32" in v) {
      o.u32(4);
      o.u32(v.u32);
    } else if ("i32" in v) {
      o.u32(5);
      o.i32(v.i32);
    } else if ("u64" in v) {
      o.u32(10);
      o.u64(v.u64);
    } else if ("f32" in v) {
      o.u32(6);
      o.f32(v.f32);
    } else if ("bool" in v) {
      o.u32(7);
      o.push(Buffer.from([v.bool ? 1 : 0]));
    } else if ("str" in v) {
      o.u32(8);
      o.str(v.str);
    } else if ("arrU32" in v) {
      o.u32(9);
      o.u32(4);
      o.u64(v.arrU32.length);
      v.arrU32.forEach((x) => o.u32(x));
    } else if ("arrI32" in v) {
      o.u32(9);
      o.u32(5);
      o.u64(v.arrI32.length);
      v.arrI32.forEach((x) => o.i32(x));
    } else {
      o.u32(9);
      o.u32(8);
      o.u64(v.arrStr.length);
      v.arrStr.forEach((x) => o.str(x));
    }
  }
  const align = spec.alignment ?? 32;
  const padTo = (n: number) => Math.ceil(n / align) * align;
  let offset = 0;
  for (const t of spec.tensors) {
    o.str(t.name);
    o.u32(t.dims.length);
    t.dims.forEach((d) => o.u64(d));
    o.u32(t.type);
    o.u64(offset);
    offset = padTo(offset + tensorBytes(t));
  }
  o.push(Buffer.alloc(padTo(o.length) - o.length));
  o.push(Buffer.alloc(offset));
  return Buffer.concat(o.parts);
}

export interface ModelSpec {
  arch?: string;
  layers: number;
  embd: number;
  heads: number;
  kvHeads: number;
  ffn: number;
  vocab: number;
  ctx?: number;
  /** MoE: number of experts, active per token, and the expert FFN width. */
  moe?: { experts: number; active: number; ffn: number };
  fileType?: number;
  /** Extra metadata, e.g. a vocabulary long enough to be skipped. */
  extra?: Record<string, MetaValue>;
}

/** A llama-style model (dense or MoE) with Q4_K weights, F32 norms and a Q6_K output. */
export function modelSpec(m: ModelSpec): GgufSpec {
  const arch = m.arch ?? (m.moe ? "qwen3moe" : "qwen3");
  const headDim = m.embd / m.heads;
  const tensors: TensorSpec[] = [{ name: "token_embd.weight", dims: [m.embd, m.vocab], type: 12 }];
  for (let i = 0; i < m.layers; i++) {
    const b = `blk.${i}.`;
    tensors.push(
      { name: `${b}attn_norm.weight`, dims: [m.embd], type: 0 },
      { name: `${b}attn_q.weight`, dims: [m.embd, m.heads * headDim], type: 12 },
      { name: `${b}attn_k.weight`, dims: [m.embd, m.kvHeads * headDim], type: 12 },
      { name: `${b}attn_v.weight`, dims: [m.embd, m.kvHeads * headDim], type: 12 },
      { name: `${b}attn_output.weight`, dims: [m.heads * headDim, m.embd], type: 12 },
      { name: `${b}ffn_norm.weight`, dims: [m.embd], type: 0 },
    );
    if (m.moe) {
      const { experts, ffn } = m.moe;
      tensors.push(
        { name: `${b}ffn_gate_inp.weight`, dims: [m.embd, experts], type: 0 },
        { name: `${b}ffn_gate_exps.weight`, dims: [m.embd, ffn, experts], type: 12 },
        { name: `${b}ffn_up_exps.weight`, dims: [m.embd, ffn, experts], type: 12 },
        { name: `${b}ffn_down_exps.weight`, dims: [ffn, m.embd, experts], type: 12 },
      );
    } else {
      tensors.push(
        { name: `${b}ffn_gate.weight`, dims: [m.embd, m.ffn], type: 12 },
        { name: `${b}ffn_up.weight`, dims: [m.embd, m.ffn], type: 12 },
        { name: `${b}ffn_down.weight`, dims: [m.ffn, m.embd], type: 12 },
      );
    }
  }
  tensors.push(
    { name: "output_norm.weight", dims: [m.embd], type: 0 },
    { name: "output.weight", dims: [m.embd, m.vocab], type: 14 },
  );
  const metadata: Record<string, MetaValue> = {
    "general.architecture": { str: arch },
    "general.name": { str: `test-${arch}` },
    "general.file_type": { u32: m.fileType ?? 15 },
    [`${arch}.block_count`]: { u32: m.layers },
    [`${arch}.context_length`]: { u32: m.ctx ?? 40960 },
    [`${arch}.embedding_length`]: { u32: m.embd },
    [`${arch}.feed_forward_length`]: { u32: m.ffn },
    [`${arch}.attention.head_count`]: { u32: m.heads },
    [`${arch}.attention.head_count_kv`]: { u32: m.kvHeads },
    ...(m.moe
      ? {
          [`${arch}.expert_count`]: { u32: m.moe.experts },
          [`${arch}.expert_used_count`]: { u32: m.moe.active },
        }
      : {}),
    ...m.extra,
  };
  return { metadata, tensors };
}
