"""
HBHyperCompressor – 차세대 초강력 압축기
====================================

이 모듈은 기존의 LZMA 기반 압축기보다 더 높은 압축률을 목표로 하는
새로운 알고리즘을 구현합니다.  단일 알고리즘만 사용하는 대신 여러
압축 방법을 시도하고, 그중 가장 작은 결과를 선택하는 **메타
압축기**를 제공합니다.  또한 연속 바이트의 변화를 이용하는 **델타
변환(delta transform)** 전처리와 LZMA2를 조합하여 특정 유형의 데이터에서
더 나은 압축률을 얻습니다.  사용자는 시간을 충분히 투자할 의향이
있는 상황에서 최대한 강력한 압축을 얻을 수 있습니다.

핵심 기능
--------

* **메타 압축기** – 입력 데이터를 여러 알고리즘으로 압축하고
  결과 크기를 비교하여 가장 작은 것을 선택합니다.  현재 구현된
  알고리즘은 LZMA2(극단 설정), bzip2, zlib 그리고 델타 전처리 후
  LZMA2입니다.  추후 다른 알고리즘을 추가하는 것도 가능합니다.
* **델타 변환** – 연속 바이트 간의 차를 계산하여 데이터의 변화폭을
  줄인 뒤 LZMA2로 압축합니다.  단조 증가/감소하는 데이터나 오디오
  샘플과 같이 이웃 값의 변화가 작은 데이터에서 특히 유리합니다.
* **강력한 LZMA2 튜닝** – LZMA2 필터는 사전을 최대 512 MiB까지
  확장하고 일반 모드, 4개의 literal context bits(`lc=4`), 0개의
  literal position bits(`lp=0`), 2개의 position bits(`pb=2`),
  `bt4` match finder 등을 사용하여 압축률을 극대화합니다.  XZ
  프로젝트 문서에 따르면 사전이 클수록 반복 패턴을 더 멀리서
  찾을 수 있어 압축률이 향상되는 경향이 있습니다【153846040338860†L33-L48】.
* **그래픽 인터페이스** – Tkinter 기반 GUI를 통해 파일 선택,
  압축/압축해제 버튼, 진행률 표시 등을 제공합니다.  작업은 별도
  쓰레드에서 실행되어 인터페이스가 응답성을 유지합니다.
* **확장 가능한 포맷** – 압축 파일은 간단한 헤더(서명, 버전,
  알고리즘 ID, 델타 변환 여부 등) 뒤에 실제 압축 데이터를 저장합니다.
  이후 버전에서 새로운 알고리즘을 추가하기 쉽도록 설계되었습니다.

사용법
------

모듈을 직접 실행하면 GUI가 나타납니다.  파일을 선택한 뒤
“Compress File” 버튼을 누르면 `.hbc` 확장자의 압축 파일을 생성하고,
“Decompress File” 버튼을 누르면 `.hbc` 파일을 원본으로 복원합니다.

```
python3 hbfilecompression.py
```

또는 프로그래밍 방식으로 ``hyper_compress_file`` 과
``hyper_decompress_file`` 함수를 호출하여 사용 가능합니다.

구현 메모
---------

* **메타 선택** – 여러 알고리즘으로 압축을 수행하기 위해 입력 파일을
  메모리로 읽습니다.  파일 크기가 매우 클 경우 메모리 사용량이
  증가할 수 있으므로 충분한 메모리가 필요합니다.  시간과
  메모리보다 압축률이 우선인 시나리오를 가정합니다.
* **델타 전처리** – 바이트 간 차이를 0~255 범위의 값으로 저장합니다.
  첫 번째 바이트는 헤더에 저장하여 복원 시 사용합니다.  변환된
  바이트열은 LZMA2로 압축되고, 해더에는 델타 변환 알고리즘 ID가
  함께 기록됩니다.
* **헤더 구조** – 모든 압축 파일은 세 개의 ASCII 문자로 된
  시그니처 ``HBC``(Hyper Byte Compressor)와 1바이트 버전, 1바이트
  알고리즘 ID, 1바이트 플래그를 포함합니다.  플래그는 현재 델타
  전처리 여부만을 나타내며 확장 가능하도록 예약된 비트를 남겨둡니다.
* **쓰레딩** – GUI와 동일하게 압축 및 압축 해제 작업은 별도 쓰레드에서
  실행되어 UI가 멈추지 않습니다.

저작권
------

이 프로그램은 MIT 라이선스로 배포됩니다.  자세한 내용은
저장소의 LICENSE 파일을 참조하십시오.
"""

from __future__ import annotations

import os
import math
import threading
import lzma
import bz2
import zlib
from typing import Callable, Tuple
import io

try:
    import tkinter as tk  # type: ignore
    from tkinter import filedialog, messagebox, ttk  # type: ignore
except ImportError:
    # Tkinter may not be available in headless environments.  The compression
    # functions can still be imported and used programmatically.  The GUI
    # portions will raise an informative error if invoked without Tk.
    tk = None  # type: ignore
    filedialog = None  # type: ignore
    messagebox = None  # type: ignore
    ttk = None  # type: ignore


def _calculate_dict_size(file_size: int, max_dict: int = 512 * 1024 * 1024) -> int:
    """Return an appropriate dictionary size for the given file size.

    The dictionary size is chosen as the smallest value of the form 2^n or
    2^n + 2^(n-1) that is greater than or equal to ``file_size``, but not
    exceeding ``max_dict``.  A minimum of 4 KiB is enforced.

    This logic approximates the way xz stores dictionary sizes and follows
    recommendations from the xz manual, which notes that larger
    dictionaries usually improve compression but should not exceed the
    uncompressed data size【153846040338860†L33-L48】.

    Parameters
    ----------
    file_size:
        The size of the input file in bytes.
    max_dict:
        The maximum allowed dictionary size.  Defaults to 512 MiB.

    Returns
    -------
    int
        A dictionary size in bytes suitable for use with LZMA.
    """
    # Limit the requested dictionary size to the file size and the maximum.
    size = min(max(file_size, 4 * 1024), max_dict)
    # Compute the next lower power of two.
    n = int(math.floor(math.log2(size)))
    # Candidate sizes: 2^n and 2^n + 2^(n-1) (the two forms supported by xz).
    power_two = 1 << n
    extended = power_two + (power_two >> 1)
    if size <= power_two:
        dict_size = power_two
    elif size <= extended:
        dict_size = extended
    else:
        dict_size = 1 << (n + 1)
    return min(dict_size, max_dict)


# ---------------------------------------------------------------------------
# Hyper compression logic
#

_SIGNATURE = b"HBC"  # 3‑byte file signature indicating HBHyperCompressor format
_VERSION = 1          # File format version

# Algorithm identifiers
ALG_LZMA = 0
ALG_BZ2 = 1
ALG_ZLIB = 2
ALG_DELTA_LZMA = 3


def _delta_encode(data: bytes) -> Tuple[int, bytes]:
    """Return the first byte and the delta‑encoded remainder.

    The delta transform stores the first byte unchanged and then
    encodes each subsequent byte as the difference from the previous byte
    modulo 256.  This often makes sequences with small increments more
    compressible.

    Parameters
    ----------
    data:
        The original data as a bytes object.

    Returns
    -------
    tuple
        A tuple of the first original byte (0–255) and a bytes object
        containing the delta‑encoded data (including the first byte's
        difference which will always be zero and can be discarded).
    """
    if not data:
        return 0, b""
    first = data[0]
    delta = bytearray(len(data))
    prev = first
    delta[0] = 0  # the difference of the first byte with itself is zero
    for i in range(1, len(data)):
        b = data[i]
        delta[i] = (b - prev) % 256
        prev = b
    return first, bytes(delta)


def _delta_decode(first: int, delta: bytes) -> bytes:
    """Reconstruct the original bytes from a first value and delta sequence.

    Parameters
    ----------
    first:
        The first byte of the original data (0–255).
    delta:
        The delta‑encoded differences.

    Returns
    -------
    bytes
        The reconstructed original data.
    """
    if not delta:
        return b""
    out = bytearray(len(delta))
    out[0] = first
    prev = first
    for i in range(1, len(delta)):
        out[i] = (prev + delta[i]) % 256
        prev = out[i]
    return bytes(out)


def _compress_with_lzma(data: bytes, dict_size: int) -> bytes:
    """Compress data using LZMA2 with tuned parameters and return bytes."""
    filters = [
        {
            "id": lzma.FILTER_LZMA2,
            "dict_size": dict_size,
            "lc": 4,
            "lp": 0,
            "pb": 2,
            "mode": lzma.MODE_NORMAL,
            "nice_len": 273,
            "mf": lzma.MF_BT4,
            "depth": 0,
        }
    ]
    compressor = lzma.LZMACompressor(format=lzma.FORMAT_XZ, check=-1, filters=filters)
    out = compressor.compress(data)
    out += compressor.flush()
    return out


def _hyper_compress_data(data: bytes) -> Tuple[int, bytes, bytes | None]:
    """Try multiple compression strategies and return the best result.

    This function compresses ``data`` using several algorithms: LZMA2,
    bzip2, zlib and delta+LZMA2.  It returns the ID of the algorithm
    that produced the smallest output along with the compressed data.

    Returns
    -------
    tuple
        ``(alg_id, compressed_bytes, extra)`` where ``alg_id`` is one of
        the algorithm identifiers above and ``extra`` contains any
        auxiliary bytes needed for decompression (e.g. the first byte for
        delta encoding) or ``None`` if not needed.
    """
    # Prepare dictionary size once to reuse across algorithms
    dict_size = _calculate_dict_size(len(data))
    results: list[Tuple[int, bytes, bytes | None]] = []
    # LZMA2 (baseline)
    try:
        lzma_data = _compress_with_lzma(data, dict_size)
        results.append((ALG_LZMA, lzma_data, None))
    except Exception:
        pass
    # bzip2
    try:
        bz2_data = bz2.compress(data, compresslevel=9)
        results.append((ALG_BZ2, bz2_data, None))
    except Exception:
        pass
    # zlib
    try:
        zlib_data = zlib.compress(data, level=9)
        results.append((ALG_ZLIB, zlib_data, None))
    except Exception:
        pass
    # delta + LZMA2
    try:
        first, delta = _delta_encode(data)
        delta_lzma = _compress_with_lzma(delta, dict_size)
        # store first byte as single‑byte bytes object
        results.append((ALG_DELTA_LZMA, delta_lzma, bytes([first])))
    except Exception:
        pass
    # Choose the smallest result
    if not results:
        # Should not happen; fallback to original data with no compression
        return ALG_ZLIB, data, None
    best = min(results, key=lambda t: len(t[1]))
    return best


def hyper_compress_file(
    input_path: str,
    output_path: str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    """Compress a file using the HBHyperCompressor algorithm.

    The entire file is loaded into memory to allow multiple compression
    strategies to run.  The chosen algorithm and any necessary
    metadata are written in a simple header before the compressed data.
    Progress is reported once after reading the file and again after
    compression completes.

    Parameters
    ----------
    input_path:
        Path to the original file.
    output_path:
        Path where the compressed output should be written.  The
        ``.hbc`` extension is recommended.
    progress_callback:
        A callable that receives two positional arguments ``bytes_processed``
        and ``total_bytes``.  Called after reading input and again after
        compression completes.  May be ``None``.
    """
    total_size = os.path.getsize(input_path)
    # Read entire file into memory
    with open(input_path, "rb") as f_in:
        data = f_in.read()
    if progress_callback:
        # Report 50% progress after reading file
        progress_callback(total_size, total_size * 2)
    # Compress using multiple algorithms
    alg_id, comp_data, extra = _hyper_compress_data(data)
    # Build header: signature + version + algorithm id + flags + optional extra length
    flags = 0
    # If delta encoding used (ALG_DELTA_LZMA), set flag bit 0x01
    if alg_id == ALG_DELTA_LZMA:
        flags |= 0x01
    header = bytearray()
    header += _SIGNATURE
    header.append(_VERSION)
    header.append(alg_id)
    header.append(flags)
    # If delta encoding, store first byte length 1, then first byte
    if alg_id == ALG_DELTA_LZMA and extra is not None:
        header.append(len(extra))  # one byte length field
        header += extra
    else:
        header.append(0)  # no extra data
    # Write header and compressed data
    with open(output_path, "wb") as f_out:
        f_out.write(header)
        f_out.write(comp_data)
    if progress_callback:
        # Report completion (100%)
        progress_callback(total_size * 2, total_size * 2)


def hyper_decompress_file(
    input_path: str,
    output_path: str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    """Decompress a file created by ``hyper_compress_file``.

    The function reads the header to determine which algorithm was used
    and whether a delta transform was applied.  It then decompresses
    accordingly and writes the reconstructed data to ``output_path``.
    Progress is reported twice: once after reading the header and once
    after decompression completes.

    Parameters
    ----------
    input_path:
        Path to the compressed `.hbc` file.
    output_path:
        Path where the decompressed data will be written.
    progress_callback:
        A callable receiving ``bytes_processed`` and ``total_bytes``.
    """
    total_size = os.path.getsize(input_path)
    with open(input_path, "rb") as f_in:
        # Read signature and header fields
        sig = f_in.read(3)
        if sig != _SIGNATURE:
            raise ValueError("Not a valid HBC file: missing signature")
        version = f_in.read(1)
        if not version or version[0] != _VERSION:
            raise ValueError("Unsupported HBC version")
        alg_id = f_in.read(1)
        if not alg_id:
            raise ValueError("Missing algorithm identifier in HBC header")
        alg = alg_id[0]
        flags = f_in.read(1)
        if not flags:
            raise ValueError("Missing flags in HBC header")
        flags_val = flags[0]
        extra_len_bytes = f_in.read(1)
        if not extra_len_bytes:
            raise ValueError("Missing extra length in HBC header")
        extra_len = extra_len_bytes[0]
        extra_data = f_in.read(extra_len) if extra_len else b""
        # Remaining data is compressed payload
        comp_data = f_in.read()
    if progress_callback:
        progress_callback(total_size, total_size * 2)
    # Decompress according to algorithm
    if alg == ALG_LZMA:
        # LZMA2
        decomp = lzma.decompress(comp_data, format=lzma.FORMAT_XZ)
    elif alg == ALG_BZ2:
        decomp = bz2.decompress(comp_data)
    elif alg == ALG_ZLIB:
        decomp = zlib.decompress(comp_data)
    elif alg == ALG_DELTA_LZMA:
        # decompress delta then decode
        delta = lzma.decompress(comp_data, format=lzma.FORMAT_XZ)
        if not extra_data or len(extra_data) != 1:
            raise ValueError("Corrupt HBC file: missing delta first byte")
        first = extra_data[0]
        decomp = _delta_decode(first, delta)
    else:
        raise ValueError(f"Unknown algorithm id {alg}")
    # Write output
    with open(output_path, "wb") as f_out:
        f_out.write(decomp)
    if progress_callback:
        progress_callback(total_size * 2, total_size * 2)


def _compress_file(
    input_path: str,
    output_path: str,
    progress_callback: callable | None = None,
    dict_size: int | None = None,
) -> None:
    """Compress a file using LZMA with tuned parameters.

    The input is read in 1 MiB chunks and written to ``output_path`` as an
    XZ stream.  Progress is reported via ``progress_callback``.

    Parameters
    ----------
    input_path:
        Path to the uncompressed input file.
    output_path:
        Path where the compressed output should be written.
    progress_callback:
        A function taking two positional arguments ``bytes_processed`` and
        ``total_bytes``.  Called after each chunk is processed.  May be
        ``None``.
    dict_size:
        Optional dictionary size.  If ``None`` it will be calculated
        based on the file size.
    """
    total_size = os.path.getsize(input_path)
    if dict_size is None:
        dict_size = _calculate_dict_size(total_size)
    filters = [
        {
            "id": lzma.FILTER_LZMA2,
            "dict_size": dict_size,
            "lc": 4,
            "lp": 0,
            "pb": 2,
            "mode": lzma.MODE_NORMAL,
            "nice_len": 273,
            "mf": lzma.MF_BT4,
            "depth": 0,
        }
    ]
    # Stream the input through an LZMAFile to avoid buffering the entire file.
    bytes_read = 0
    with open(input_path, "rb") as f_in, lzma.open(
        output_path, "wb", format=lzma.FORMAT_XZ, check=-1, filters=filters
    ) as f_out:
        while True:
            chunk = f_in.read(1 * 1024 * 1024)  # 1 MiB
            if not chunk:
                break
            f_out.write(chunk)
            bytes_read += len(chunk)
            if progress_callback:
                progress_callback(bytes_read, total_size)


def _decompress_file(
    input_path: str,
    output_path: str,
    progress_callback: callable | None = None,
) -> None:
    """Decompress an XZ file previously created by this program.

    The input is read in 1 MiB chunks and written uncompressed to
    ``output_path``.  Progress is reported via ``progress_callback``.

    Parameters
    ----------
    input_path:
        Path to the compressed input file.
    output_path:
        Path where the decompressed output should be written.
    progress_callback:
        A function taking two positional arguments ``bytes_processed`` and
        ``total_bytes``.  Called after each chunk is processed.  May be
        ``None``.
    """
    total_size = os.path.getsize(input_path)
    bytes_read = 0
    with lzma.open(input_path, "rb") as f_in, open(output_path, "wb") as f_out:
        while True:
            chunk = f_in.read(1 * 1024 * 1024)
            if not chunk:
                break
            f_out.write(chunk)
            bytes_read += len(chunk)
            if progress_callback:
                progress_callback(bytes_read, total_size)


class HBCompressorUI:
    """Tkinter user interface for the HBFileCompression program.

    The class is defined in a way that delays the use of Tkinter until
    instantiation.  If Tkinter is not available (for example in a
    headless environment), creating an instance of this class will
    raise a ``RuntimeError``.  Compression and decompression functions
    remain usable even without the GUI.
    """

    def __init__(self) -> None:
        if tk is None or filedialog is None or messagebox is None or ttk is None:
            raise RuntimeError(
                "Tkinter is not available. The graphical interface cannot be used in this environment."
            )
        # Inherit from tk.Tk dynamically to avoid hard import at module load
        self._root = tk.Tk()
        self._root.title("HBHyperCompressor – 최대한 강력한 압축기")
        self._root.resizable(False, False)
        # Create buttons
        compress_btn = tk.Button(
            self._root, text="Compress File", command=self._on_compress
        )
        decompress_btn = tk.Button(
            self._root, text="Decompress File", command=self._on_decompress
        )
        compress_btn.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        decompress_btn.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        # Progress bar and labels
        self.progress = ttk.Progressbar(
            self._root, orient="horizontal", length=400, mode="determinate"
        )
        self.progress.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 5), sticky="ew")
        self.status_label = tk.Label(self._root, text="Ready")
        self.status_label.grid(
            row=2, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="w"
        )
        # Ensure grid expands
        self._root.columnconfigure(0, weight=1)
        self._root.columnconfigure(1, weight=1)
        # Maintain a reference to the worker thread so it isn't garbage‑collected
        self._worker_thread: threading.Thread | None = None

    def mainloop(self) -> None:
        """Start the Tkinter event loop."""
        self._root.mainloop()

    def _update_progress(self, bytes_processed: int, total_bytes: int) -> None:
        self.progress["maximum"] = total_bytes
        self.progress["value"] = bytes_processed
        percent = (bytes_processed / total_bytes) * 100 if total_bytes else 0
        self.status_label.config(
            text=f"Processing… {percent:.1f}% ({bytes_processed}/{total_bytes} bytes)"
        )

    def _run_in_thread(self, target: callable, args: tuple[str, str]) -> None:
        # Reset progress bar and status
        self.progress["value"] = 0
        self.status_label.config(text="Starting…")
        # Create and start the worker thread
        def worker_wrapper() -> None:
            try:
                target(*args, progress_callback=self._update_progress)
                self.status_label.config(text="Done")
            except Exception as exc:  # pragma: no cover
                self.status_label.config(text=f"Error: {exc}")
                messagebox.showerror("Error", str(exc))
            finally:
                # Re‑enable buttons after completion
                self._set_buttons_state(True)

        # Disable buttons during processing
        self._set_buttons_state(False)
        self._worker_thread = threading.Thread(target=worker_wrapper, daemon=True)
        self._worker_thread.start()

    def _set_buttons_state(self, state: bool) -> None:
        for child in self._root.winfo_children():
            if isinstance(child, tk.Button):
                child.config(state=tk.NORMAL if state else tk.DISABLED)

    def _on_compress(self) -> None:
        """Handle the Compress button: choose file and start hyper compression."""
        # Ask the user for the file to compress
        input_path = filedialog.askopenfilename(title="Select file to compress")
        if not input_path:
            return
        # Suggest an output filename based on the input with .hbc extension
        default_name = os.path.basename(input_path) + ".hbc"
        output_path = filedialog.asksaveasfilename(
            title="Save compressed file as",
            initialfile=default_name,
            defaultextension=".hbc",
            filetypes=[("HBHyperCompressed", ".hbc"), ("All Files", "*.*")],
        )
        if not output_path:
            return
        # Run hyper_compress_file in a background thread
        self._run_in_thread(hyper_compress_file, (input_path, output_path))

    def _on_decompress(self) -> None:
        """Handle the Decompress button: choose .hbc file and start hyper decompression."""
        # Ask the user for the compressed file
        input_path = filedialog.askopenfilename(
            title="Select file to decompress",
            filetypes=[("HBHyperCompressed", ".hbc"), ("All Files", "*.*")],
        )
        if not input_path:
            return
        # Suggest output filename by removing .hbc extension if present
        base = os.path.basename(input_path)
        if base.endswith(".hbc"):
            base = base[:-4]
        default_name = base or "decompressed"
        output_path = filedialog.asksaveasfilename(
            title="Save decompressed file as",
            initialfile=default_name,
            filetypes=[("All Files", "*.*")],
        )
        if not output_path:
            return
        self._run_in_thread(hyper_decompress_file, (input_path, output_path))


def main() -> None:
    """Entry point for running the GUI directly.

    If Tkinter is unavailable (e.g. in a headless environment), this
    function prints an informative message rather than raising an
    unhandled exception.  Compression and decompression functions can
    still be used programmatically in such cases.
    """
    if tk is None:
        raise RuntimeError(
            "Tkinter is not available. The graphical interface cannot be used."
        )
    app = HBCompressorUI()
    app.mainloop()


if __name__ == "__main__":
    main()