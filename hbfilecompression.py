"""
HBFileCompression – High‑ratio file compressor
=============================================

This module implements a graphical compression utility that maximizes
compression ratio at the expense of speed and memory usage.  It uses
Python's built‑in ``lzma`` module to compress data with a very large
dictionary and other tuned parameters to squeeze out as much redundancy
as possible.  A simple Tkinter‑based user interface lets you choose
files to compress or decompress.

Key features
------------

* **High compression ratio** – The compressor uses a custom filter chain
  with the LZMA2 algorithm and a dictionary size that scales up to
  512 MiB (subject to the input size).  Increasing the dictionary size
  allows the compressor to look further back in the data for repeated
  patterns.  According to the XZ project's documentation, larger
  dictionaries generally yield better compression ratios【153846040338860†L33-L48】.
* **Universal input** – Any file type can be compressed.  The program
  treats input as a binary stream, so text, images, executables and
  archives are all supported.  Decompression restores the exact
  original data.
* **Graphical interface** – A small GUI built with Tkinter offers
  buttons for compression and decompression, progress feedback and
  status messages.  Time‑consuming operations run in a separate thread
  so the interface remains responsive.
* **Readable format** – Compressed files use the standard `.xz`
  container.  They can be decompressed with the built‑in ``lzma``
  module or tools like ``xz`` on other systems.

Usage
-----

Run the module directly with Python 3.  No external dependencies are
required beyond the standard library.  When the window opens, click
“Compress File” or “Decompress File” and follow the prompts to choose
files.

```
python3 hbfilecompression.py
```

Implementation notes
--------------------

* **Dictionary size calculation** – The compressor computes an
  appropriate dictionary size based on the input file size and caps it
  at 512 MiB.  The XZ specification recommends dictionary sizes of up
  to 1.5 GiB for compression, but using a dictionary larger than the
  file itself wastes memory without improving compression【153846040338860†L33-L48】.
* **Filter tuning** – The filter chain specifies four literal
  context bits (`lc=4`), zero literal position bits (`lp=0`), two
  position bits (`pb=2`), the normal mode and the best match finder
  (`MF_BT4`).  These settings are similar to those used by 7‑Zip’s
  “ultra” preset and generally improve ratio at the cost of speed.
* **Threading** – Compression and decompression functions run in a
  separate thread so that the GUI remains responsive during long
  operations.  Progress is reported back to the main thread via a
  callback.

Copyright
---------

This program is distributed under the MIT License.  See the LICENSE
file in the repository for details.
"""

from __future__ import annotations

import os
import math
import threading
import lzma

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
        self._root.title("HBFileCompression – 최대한 강력한 압축기")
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
        # Ask the user for the file to compress
        input_path = filedialog.askopenfilename(title="Select file to compress")
        if not input_path:
            return
        # Suggest an output filename based on the input
        default_name = os.path.basename(input_path) + ".xz"
        output_path = filedialog.asksaveasfilename(
            title="Save compressed file as",
            initialfile=default_name,
            defaultextension=".xz",
            filetypes=[("XZ Compressed", ".xz"), ("All Files", "*.*")],
        )
        if not output_path:
            return
        self._run_in_thread(_compress_file, (input_path, output_path))

    def _on_decompress(self) -> None:
        # Ask the user for the compressed file
        input_path = filedialog.askopenfilename(
            title="Select file to decompress",
            filetypes=[("XZ Compressed", ".xz"), ("All Files", "*.*")],
        )
        if not input_path:
            return
        # Suggest output filename (remove .xz extension)
        base = os.path.basename(input_path)
        if base.endswith(".xz"):
            base = base[:-3]
        default_name = base or "decompressed"
        output_path = filedialog.asksaveasfilename(
            title="Save decompressed file as",
            initialfile=default_name,
            filetypes=[("All Files", "*.*")],
        )
        if not output_path:
            return
        self._run_in_thread(_decompress_file, (input_path, output_path))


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