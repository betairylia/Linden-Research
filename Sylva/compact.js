// Share the exact same 256³ array between the shader and downloadable model.
window.Sylva = (() => {
  "use strict";

  function scriptData(id) {
    // A script rather than fetch keeps local file:// copies functional.
    return new Promise((resolve, reject) => {
      const el = document.createElement("script");
      el.src = "out/" + encodeURIComponent(id) + ".js";
      el.onload = () => {
        el.remove();
        if (el.scene) resolve(el.scene);
        else reject(Error("体素文件无效"));
      };
      el.onerror = () => {
        el.remove();
        reject(Error("找不到文件 out/" + id + ".js"));
      };
      document.head.append(el);
    });
  }

  async function unpack(b64) {
    const chars = atob(b64);
    const bytes = new Uint8Array(chars.length);
    for (let i = 0; i < chars.length; i++) bytes[i] = chars.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  // Keep at most one reference volume. A delta is applied to a copy.
  let reference;
  async function decode(id, asBase = false) {
    const [parent, b64] = await scriptData(id);
    if (asBase && parent) throw Error("基础模型引用错误");
    let base;
    if (parent) {
      if (reference?.id !== parent) {
        const pending = decode(parent, true);
        reference = { id: parent, pending };
        pending.catch(() => {
          if (reference?.pending === pending) reference = null;
        });
      }
      base = reference.pending;
    }
    const [bytes, scene] = await Promise.all([unpack(b64), base]);
    const voxels = scene ? scene.voxels.slice() : new Uint8Array(256 ** 3);
    const view = new DataView(bytes.buffer);
    const runs = view.getUint32(0, true);
    let offset = 0, pos = 4 + 2 * runs;
    if (pos > bytes.length) throw Error("体素数据不完整");
    for (let i = 0; i < runs; i++) {
      const color = bytes[4 + i];
      let length = bytes[4 + runs + i];
      if (length === 255) {
        length = view.getUint32(pos, true);
        pos += 4;
      }
      if (color) voxels.fill(color === 255 ? 0 : color, offset, offset + length);
      offset += length;
    }
    if (offset !== voxels.length || bytes.length < pos + 60) throw Error("体素数据尺寸错误");
    return { id, voxels, metadata: bytes.slice(pos) };
  }

  function voxFile({ voxels, metadata }) {
    // Single-model VOX 200: the 60-byte prefix ends at the XYZI count.
    // Coordinates match numpy.nonzero() on a C-contiguous array, Z fastest.
    const count = new DataView(metadata.buffer).getUint32(56, true);
    const file = new Uint8Array(metadata.length + 4 * count);
    file.set(metadata.subarray(0, 60));
    let pos = 60;
    for (let i = 0; i < voxels.length; i++) {
      if (!voxels[i]) continue;
      file[pos++] = i >>> 16;
      file[pos++] = i >>> 8;
      file[pos++] = i;
      file[pos++] = voxels[i];
    }
    if (pos !== 60 + 4 * count) throw Error("导出体素数量错误");
    file.set(metadata.subarray(60), pos);
    return file;
  }

  function bind(button, id, loaded) {
    button.onclick = async () => {
      button.disabled = true;
      button.textContent = "生成中…";
      try {
        const file = voxFile(loaded || await decode(id));
        const url = URL.createObjectURL(new Blob([file], { type: "application/octet-stream" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = id + ".vox";
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
        button.textContent = "VOX ↓";
      } catch (error) {
        button.textContent = "重试下载";
        button.title = error.message;
      } finally {
        button.disabled = false;
      }
    };
  }

  return { decode, bind, voxFile };
})();
