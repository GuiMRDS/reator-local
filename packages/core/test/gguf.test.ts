import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { GgufFormatError, readGgufHeader, readGgufSummary, splitParts } from "../src/gguf/index.ts";
import { buildGguf, modelSpec, tensorBytes, type GgufSpec } from "./helpers/gguf-writer.ts";

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(path.join(os.tmpdir(), "reator-gguf-"));
});
afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

async function write(name: string, spec: GgufSpec | Buffer): Promise<string> {
  const file = path.join(dir, name);
  await writeFile(file, Buffer.isBuffer(spec) ? spec : buildGguf(spec));
  return file;
}

const dense = modelSpec({ layers: 4, embd: 256, heads: 8, kvHeads: 2, ffn: 768, vocab: 512 });
const moe = modelSpec({
  layers: 3,
  embd: 256,
  heads: 4,
  kvHeads: 2,
  ffn: 512,
  vocab: 512,
  ctx: 32768,
  moe: { experts: 8, active: 2, ffn: 256 },
});

const sum = (spec: GgufSpec, test: (name: string) => boolean) =>
  spec.tensors.filter((t) => test(t.name)).reduce((a, t) => a + tensorBytes(t), 0);

describe("readGgufSummary", () => {
  it("describes a dense model", async () => {
    const s = await readGgufSummary(await write("dense-Q4_K_M.gguf", dense));

    expect(s).toMatchObject({
      architecture: "qwen3",
      name: "test-qwen3",
      layers: 4,
      contextLength: 40960,
      embeddingLength: 256,
      moe: null,
      quantization: "Q4_K_M",
      attention: { heads: 8, kvHeadsPerLayer: [2, 2, 2, 2], keyLength: 32, valueLength: 32 },
    });
    expect(s.bytes.experts).toBe(0);
    expect(s.bytes.attention).toBe(sum(dense, (n) => n.includes(".attn_")));
    expect(s.bytes.denseFfn).toBe(sum(dense, (n) => n.includes(".ffn_")));
    expect(s.bytes.embeddings).toBe(sum(dense, (n) => n.startsWith("token_embd")));
    expect(s.bytes.output).toBe(sum(dense, (n) => n.startsWith("output")));
    expect(s.layerBytes).toHaveLength(4);
    expect(s.layerBytes[0]!.attention).toBe(sum(dense, (n) => n.startsWith("blk.0.attn_")));
    expect(s.parameters).toBe(
      dense.tensors.reduce((a, t) => a + t.dims.reduce((x, y) => x * y, 1), 0),
    );
  });

  it("describes a MoE model and separates the experts per layer", async () => {
    const s = await readGgufSummary(await write("moe.gguf", moe));

    expect(s.architecture).toBe("qwen3moe");
    expect(s.contextLength).toBe(32768);
    expect(s.moe).toEqual({ experts: 8, activeExperts: 2, sharedExperts: null });
    const expertsPerLayer = sum(moe, (n) => n.startsWith("blk.1.") && n.includes("_exps."));
    expect(expertsPerLayer).toBeGreaterThan(0);
    expect(s.layerBytes.map((l) => l.experts)).toEqual([
      expertsPerLayer,
      expertsPerLayer,
      expertsPerLayer,
    ]);
    expect(s.bytes.experts).toBe(3 * expertsPerLayer);
    // The router stays with the dense part: it runs on whichever device holds the layer.
    expect(s.bytes.denseFfn).toBe(sum(moe, (n) => n.includes(".ffn_") && !n.includes("_exps.")));
  });

  it("accounts for every byte of tensor data", async () => {
    const file = await write("moe.gguf", moe);
    const h = await readGgufHeader(file);
    const s = await readGgufSummary(file);

    expect(s.bytes.total).toBe(h.fileSize - h.dataOffset);
    const groups = s.bytes;
    expect(
      groups.attention +
        groups.experts +
        groups.denseFfn +
        groups.other +
        groups.embeddings +
        groups.output,
    ).toBe(groups.total);
  });

  it("skips a long vocabulary without keeping it", async () => {
    const tokens = Array.from({ length: 6000 }, (_, i) => `tok${i}`);
    const file = await write(
      "vocab.gguf",
      modelSpec({
        layers: 1,
        embd: 256,
        heads: 4,
        kvHeads: 4,
        ffn: 256,
        vocab: 256,
        extra: {
          "tokenizer.ggml.tokens": { arrStr: tokens },
          "tokenizer.ggml.bos_token_id": { u32: 7 },
        },
      }),
    );
    const h = await readGgufHeader(file);

    expect(h.metadata.has("tokenizer.ggml.tokens")).toBe(false);
    expect(h.metadata.get("tokenizer.ggml.bos_token_id")).toBe(7);
    expect((await readGgufSummary(file)).layers).toBe(1);
  });

  it("reads per-layer KV heads of hybrid models", async () => {
    const spec = modelSpec({ layers: 4, embd: 256, heads: 8, kvHeads: 2, ffn: 256, vocab: 256 });
    spec.metadata["qwen3.attention.head_count_kv"] = { arrI32: [0, 0, 0, 2] };
    spec.metadata["qwen3.attention.key_length"] = { u32: 64 };
    const s = await readGgufSummary(await write("hybrid.gguf", spec));

    expect(s.attention.kvHeadsPerLayer).toEqual([0, 0, 0, 2]);
    expect(s.attention.keyLength).toBe(64);
    expect(s.attention.valueLength).toBe(32);
  });

  it("names the dominant tensor type when the file type is missing", async () => {
    const spec = modelSpec({ layers: 2, embd: 256, heads: 4, kvHeads: 4, ffn: 256, vocab: 256 });
    delete spec.metadata["general.file_type"];
    expect((await readGgufSummary(await write("nofiletype.gguf", spec))).quantization).toBe("Q4_K");
  });

  it("honours a custom alignment", async () => {
    const spec = { ...dense, alignment: 64 };
    spec.metadata = { ...dense.metadata, "general.alignment": { u32: 64 } };
    const file = await write("aligned.gguf", spec);
    const h = await readGgufHeader(file);

    expect(h.dataOffset % 64).toBe(0);
    expect((await readGgufSummary(file)).bytes.total).toBe(h.fileSize - h.dataOffset);
  });

  it("sums every part of a split model", async () => {
    const half = Math.ceil(moe.tensors.length / 2);
    const splitMeta = (no: number) => ({
      "split.no": { u32: no },
      "split.count": { u32: 2 },
    });
    const first = await write("Big-Q4_K_M-00001-of-00002.gguf", {
      metadata: { ...moe.metadata, ...splitMeta(0) },
      tensors: moe.tensors.slice(0, half),
    });
    await write("Big-Q4_K_M-00002-of-00002.gguf", {
      metadata: splitMeta(1),
      tensors: moe.tensors.slice(half),
    });
    const whole = await readGgufSummary(await write("whole.gguf", moe));
    const split = await readGgufSummary(first);

    expect(split.files.map((f) => path.basename(f))).toEqual([
      "Big-Q4_K_M-00001-of-00002.gguf",
      "Big-Q4_K_M-00002-of-00002.gguf",
    ]);
    expect(split.bytes.experts).toBe(whole.bytes.experts);
    expect(split.bytes.attention).toBe(whole.bytes.attention);
    expect(split.moe).toEqual(whole.moe);
  });

  it("fails clearly when a part is missing", async () => {
    const first = await write("Big-00001-of-00002.gguf", moe);
    await expect(readGgufSummary(first)).rejects.toThrow(/parte do modelo não encontrada/);
  });
});

describe("readGgufHeader rejects bad files", () => {
  it("is not GGUF", async () => {
    const file = await write("x.gguf", Buffer.from("not a model at all, just some text here"));
    await expect(readGgufHeader(file)).rejects.toThrow(GgufFormatError);
    await expect(readGgufHeader(file)).rejects.toThrow(/não é um arquivo GGUF/);
  });

  it("is an old version", async () => {
    const file = await write("v1.gguf", { ...dense, version: 1 });
    await expect(readGgufHeader(file)).rejects.toThrow(/versão GGUF 1/);
  });

  it("is truncated inside the header", async () => {
    const full = buildGguf(dense);
    const file = await write("cut.gguf", full.subarray(0, 300));
    await expect(readGgufHeader(file)).rejects.toThrow(/truncado/);
  });

  it("declares absurd counts", async () => {
    const b = buildGguf(dense);
    b.writeBigUInt64LE(1n << 40n, 8); // tensor count
    const file = await write("huge.gguf", b);
    await expect(readGgufHeader(file)).rejects.toThrow(/tensores demais/);
  });
});

describe("splitParts", () => {
  it("lists every part from any of them", () => {
    expect(splitParts(path.join("m", "Big-00002-of-00003.gguf"))).toEqual([
      path.join("m", "Big-00001-of-00003.gguf"),
      path.join("m", "Big-00002-of-00003.gguf"),
      path.join("m", "Big-00003-of-00003.gguf"),
    ]);
  });

  it("is null for a single file", () => {
    expect(splitParts("Qwen3-8B-Q4_K_M.gguf")).toBeNull();
  });
});
