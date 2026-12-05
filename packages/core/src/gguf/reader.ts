import { open, type FileHandle } from "node:fs/promises";
import path from "node:path";

/**
 * Reads the header of a GGUF file (metadata and tensor list) without touching the weights.
 * Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md (versions 2 and 3).
 */

export class GgufFormatError extends Error {
  constructor(
    readonly file: string,
    message: string,
  ) {
    super(`${path.basename(file)}: ${message}`);
  }
}

export type GgufValue = number | bigint | boolean | string | GgufValue[];

export interface GgufTensor {
  name: string;
  dims: number[];
  /** ggml_type id. */
  type: number;
  /** Offset inside the file's tensor data region. */
  offset: number;
  /** Bytes the tensor takes in the file (offset distance, padding included). */
  sizeBytes: number;
}

export interface GgufHeader {
  version: number;
  /** Scalars and short arrays only: long arrays (the tokenizer's vocabulary) are skipped. */
  metadata: Map<string, GgufValue>;
  tensors: GgufTensor[];
  /** Where the tensor data starts in the file. */
  dataOffset: number;
  fileSize: number;
}

const MAGIC = 0x46554747; // "GGUF" read as little-endian u32
const DEFAULT_ALIGNMENT = 32;
/** Arrays longer than this are skipped, not kept (vocabularies have 100k+ entries). */
const MAX_KEPT_ARRAY = 4096;
/** Sanity limits against corrupt or hostile headers. */
const MAX_STRING = 1 << 24;
const MAX_COUNT = 1 << 24;
const MAX_DIMS = 8;
const CHUNK = 1 << 20;

/** GGUF metadata value types. */
const T = {
  U8: 0,
  I8: 1,
  U16: 2,
  I16: 3,
  U32: 4,
  I32: 5,
  F32: 6,
  Bool: 7,
  Str: 8,
  Arr: 9,
  U64: 10,
  I64: 11,
  F64: 12,
} as const;
const FIXED_SIZE: Record<number, number> = {
  [T.U8]: 1,
  [T.I8]: 1,
  [T.U16]: 2,
  [T.I16]: 2,
  [T.U32]: 4,
  [T.I32]: 4,
  [T.F32]: 4,
  [T.Bool]: 1,
  [T.U64]: 8,
  [T.I64]: 8,
  [T.F64]: 8,
};

/** Sequential reader over a file handle, refilled in 1 MiB chunks. */
class Cursor {
  private buf = Buffer.alloc(0);
  private bufStart = 0;
  pos = 0;

  constructor(
    private readonly fh: FileHandle,
    private readonly file: string,
    readonly size: number,
  ) {}

  private async ensure(n: number): Promise<void> {
    const have = this.bufStart + this.buf.length - this.pos;
    if (have >= n) return;
    if (this.pos + n > this.size) throw new GgufFormatError(this.file, "cabeçalho truncado");
    const len = Math.min(Math.max(n, CHUNK), this.size - this.pos);
    const next = Buffer.alloc(len);
    const { bytesRead } = await this.fh.read(next, 0, len, this.pos);
    if (bytesRead < n) throw new GgufFormatError(this.file, "cabeçalho truncado");
    this.buf = next.subarray(0, bytesRead);
    this.bufStart = this.pos;
  }

  private async take(n: number): Promise<Buffer> {
    await this.ensure(n);
    const at = this.pos - this.bufStart;
    this.pos += n;
    return this.buf.subarray(at, at + n);
  }

  async u32(): Promise<number> {
    return (await this.take(4)).readUInt32LE(0);
  }

  async u64(): Promise<number> {
    const v = (await this.take(8)).readBigUInt64LE(0);
    if (v > BigInt(Number.MAX_SAFE_INTEGER))
      throw new GgufFormatError(this.file, "valor grande demais");
    return Number(v);
  }

  async count(what: string): Promise<number> {
    const n = await this.u64();
    if (n > MAX_COUNT) throw new GgufFormatError(this.file, `${what} demais (${n})`);
    return n;
  }

  async string(): Promise<string> {
    const n = await this.u64();
    if (n > MAX_STRING) throw new GgufFormatError(this.file, "texto grande demais no cabeçalho");
    return (await this.take(n)).toString("utf8");
  }

  skip(n: number): void {
    const have = this.bufStart + this.buf.length - this.pos;
    if (n <= have) {
      this.pos += n;
      return;
    }
    if (this.pos + n > this.size) throw new GgufFormatError(this.file, "cabeçalho truncado");
    this.pos += n;
  }

  async scalar(type: number): Promise<GgufValue> {
    const size = FIXED_SIZE[type];
    if (size === undefined)
      throw new GgufFormatError(this.file, `tipo de valor desconhecido ${type}`);
    const b = await this.take(size);
    switch (type) {
      case T.U8:
        return b.readUInt8(0);
      case T.I8:
        return b.readInt8(0);
      case T.U16:
        return b.readUInt16LE(0);
      case T.I16:
        return b.readInt16LE(0);
      case T.U32:
        return b.readUInt32LE(0);
      case T.I32:
        return b.readInt32LE(0);
      case T.F32:
        return b.readFloatLE(0);
      case T.Bool:
        return b.readUInt8(0) !== 0;
      case T.U64: {
        const v = b.readBigUInt64LE(0);
        return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v;
      }
      case T.I64: {
        const v = b.readBigInt64LE(0);
        return v <= BigInt(Number.MAX_SAFE_INTEGER) && v >= BigInt(Number.MIN_SAFE_INTEGER)
          ? Number(v)
          : v;
      }
      default:
        return b.readDoubleLE(0);
    }
  }

  /** Reads a value; returns undefined for arrays too long to keep (they are skipped). */
  async value(type: number): Promise<GgufValue | undefined> {
    if (type === T.Str) return this.string();
    if (type !== T.Arr) return this.scalar(type);
    const itemType = await this.u32();
    const n = await this.count("itens");
    if (n > MAX_KEPT_ARRAY) {
      await this.skipItems(itemType, n);
      return undefined;
    }
    const out: GgufValue[] = [];
    for (let i = 0; i < n; i++) {
      const v = await this.value(itemType);
      if (v !== undefined) out.push(v);
    }
    return out;
  }

  private async skipItems(itemType: number, n: number): Promise<void> {
    const fixed = FIXED_SIZE[itemType];
    if (fixed !== undefined) {
      this.skip(fixed * n);
      return;
    }
    for (let i = 0; i < n; i++) {
      if (itemType === T.Str) {
        const len = await this.u64();
        if (len > MAX_STRING)
          throw new GgufFormatError(this.file, "texto grande demais no cabeçalho");
        this.skip(len);
      } else if (itemType === T.Arr) {
        const inner = await this.u32();
        await this.skipItems(inner, await this.count("itens"));
      } else {
        throw new GgufFormatError(this.file, `tipo de valor desconhecido ${itemType}`);
      }
    }
  }
}

export async function readGgufHeader(file: string): Promise<GgufHeader> {
  const fh = await open(file, "r");
  try {
    const { size } = await fh.stat();
    const c = new Cursor(fh, file, size);
    if (size < 24 || (await c.u32()) !== MAGIC)
      throw new GgufFormatError(file, "não é um arquivo GGUF");
    const version = await c.u32();
    if (version !== 2 && version !== 3)
      throw new GgufFormatError(file, `versão GGUF ${version} não suportada`);
    const tensorCount = await c.count("tensores");
    const kvCount = await c.count("metadados");

    const metadata = new Map<string, GgufValue>();
    for (let i = 0; i < kvCount; i++) {
      const key = await c.string();
      const v = await c.value(await c.u32());
      if (v !== undefined) metadata.set(key, v);
    }

    const raw: Omit<GgufTensor, "sizeBytes">[] = [];
    for (let i = 0; i < tensorCount; i++) {
      const name = await c.string();
      const nDims = await c.u32();
      if (nDims > MAX_DIMS)
        throw new GgufFormatError(file, `tensor ${name} com ${nDims} dimensões`);
      const dims: number[] = [];
      for (let d = 0; d < nDims; d++) dims.push(await c.u64());
      const type = await c.u32();
      const offset = await c.u64();
      raw.push({ name, dims, type, offset });
    }

    const alignRaw = metadata.get("general.alignment");
    const alignment = typeof alignRaw === "number" && alignRaw > 0 ? alignRaw : DEFAULT_ALIGNMENT;
    const dataOffset = Math.ceil(c.pos / alignment) * alignment;
    const dataSize = size - dataOffset;
    if (dataSize < 0) throw new GgufFormatError(file, "cabeçalho truncado");

    // Sizes from the distance to the next tensor: exact for every ggml type, known or not.
    const byOffset = raw
      .map((t, i) => ({ i, offset: t.offset }))
      .sort((a, b) => a.offset - b.offset);
    const sizes = new Array<number>(raw.length).fill(0);
    for (let k = 0; k < byOffset.length; k++) {
      const end = k + 1 < byOffset.length ? byOffset[k + 1]!.offset : dataSize;
      const cur = byOffset[k]!;
      if (cur.offset > dataSize || end < cur.offset)
        throw new GgufFormatError(file, "tensor fora do arquivo");
      sizes[cur.i] = end - cur.offset;
    }
    return {
      version,
      metadata,
      tensors: raw.map((t, i) => ({ ...t, sizeBytes: sizes[i]! })),
      dataOffset,
      fileSize: size,
    };
  } finally {
    await fh.close();
  }
}
