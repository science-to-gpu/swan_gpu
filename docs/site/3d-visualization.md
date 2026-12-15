# 3D & Game-Engine Visualization Bridge (`SWG-VIZ/1`)

!!! note "Availability on `main` (post-`v2.2.0`)"
    `tools/swg_viz/` was added on `main` **after** the immutable `v2.2.0` release tag and will be bundled in the next numbered release. It is an offline post-processing bridge only — it makes **zero changes** to the SWAN_GPU solver core (`src/`, `host/`), bit-exactness, `features.yaml` admission, or `VERSION`.

**`swg_viz`** (`tools/swg_viz/`) is a generic, pure-Python standard-library converter that bridges physical spectral wave simulations on **regular, axis-aligned Cartesian SWAN 41.51 / `SWAN_GPU` grids (`BLOCK ... LAYOUT 3`)** directly into real-time 3D and game engines — **Unreal Engine 5**, **Blender**, **WebGPU / Three.js**, **Unity**, and **Godot**.

---

## 1. What It Is For (Hybrid Physical + Real-Time Rendering)

Spectral coastal wave models like SWAN compute the **phase-averaged** physics of ocean waves across kilometres of complex bathymetry — shoaling, refraction over reefs and shoals, diffraction, whitecapping, depth-induced breaking ($Q_b$, `Ssurf` / `DISSURF`), bottom orbital velocity ($U_{\mathrm{bot}}$), and full 2D directional variance spectra $E(f, \theta)$. Meanwhile, 3D engines excel at rendering **phase-resolved** animated water surfaces, crests, breaking foam, caustics, and underwater seabeds at 60–120 FPS.

`swg_viz` connects the two worlds cleanly without tying your workflow to any specific site or external Python package:

```text
  Regular Axis-Aligned Cartesian SWAN 41.51 / SWAN_GPU Run
  ├── BLOCK 'COMPGRID' *.mat      (LAYOUT 3: Xp, Yp, Botlev/Depth, Hsig, RTpeak, Dir, Dspr, Qb, Ssurf, Ubot, ...)
  ├── SPECOUT SPEC2D   *.spc      (optional 2D directional spectrum E(f, theta), VaDens or EnDens)
  ├── INPUT            (optional) (SET LEVEL / DEPMIN / RHO / GRAV / NAUTICAL|CARTESIAN, CGRID)
  └── bottom.bot       (optional) (static bathymetry grid, idla = 1 | 3 | 4)
             │
             ▼  PYTHONPATH=tools python3 -B -m swg_viz export ...
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Strict SWG-VIZ/1 JSON (--out scene.json)                         │
  │    • Finite quantized uint16/uint8 base64 rasters (no NaN/Inf)      │
  │    • Wet-only bed_slope |grad(h)| & per-scenario Iribarren index xi │
  │    • Circular-safe (sin/cos) directional resampling across 0°/360°  │
  │    • Optional embedded E(f, theta) float32 spectrum + verified Hs   │
  │                                                                     │
  │ 2. Direct 3D-Engine Texture Pack (--textures-dir textures/)         │
  │    • North-up lossless 16-bit / 8-bit PNG maps (zero text chunks)   │
  │    • Hardware-filterable dir_sincos_rgb16 & breaking_rgb16 maps     │
  │    • Optional raw float32 spectrum (<file_prefix>_spectrum_2d.f32)  │
  │    • textures_manifest.json with exact bounds, texel-center UVs     │
  └─────────────────────────────────────────────────────────────────────┘
             │
             ▼
  Unreal Engine 5 · Blender · WebGPU / Three.js · Unity · Godot
```

---

## 2. Requirements & Invocation

- **Dependencies:** **Python 3 standard library only** (no third-party packages such as NumPy, Pillow, or SciPy). Runs directly from the repository `tools/` directory (reusing `tools/swgcmp/strictjson.py` for strict fail-closed JSON validation).
- **Recommended CLI invocation (from repository root):**

```bash
PYTHONPATH=tools python3 -B -m swg_viz export --help
PYTHONPATH=tools python3 -B -m swg_viz validate --help
PYTHONPATH=tools python3 -B -m swg_viz selftest
```

- **Isolated-mode invocation (`python3 -I` ignores `PYTHONPATH` by design):**

```bash
python3 -I -B tools/swg_viz/__main__.py selftest
python3 -I -B -m unittest discover -s tools/swg_viz -t tools -v
```

---

## 3. Quickstart Workflow

### Step 1: Request SWAN Output Fields in Your `INPUT` Deck

Add a MATLAB Level-5 `BLOCK` directive using **`LAYOUT 3`** (standard South→North, West→East regular Cartesian layout) and an optional `SPECOUT SPEC2D` boundary/buoy spectrum:

```fortran
BLOCK 'COMPGRID' NOHEAD 'wavefield.mat' LAYOUT 3 &
      XP YP BOTLEV DEP HSIGN RTP TM01 DIR DSPR QB DISSURF UBOT
POINTS 'OFFSHORE' 500.0 1000.0
SPECOUT 'OFFSHORE' SPEC2D ABS 'offshore.spc'
```

`swg_viz` reads both uncompressed and zlib-compressed (`miCOMPRESSED`) MAT-5 files, little-endian (`IM`) and big-endian (`MI`), single-step stationary outputs and multi-step nonstationary timestamped variables (`Hsig_YYYYMMDD_HHMMSS`, etc.), and standard SWAN variable aliases (`Depth`/`DEPTH`, `Hsig`/`HSIGN`, `RTpeak`/`TPsmoo`/`Tp`, `Tm01`/`Tm02`, `Dir`/`PkDir`/`Pdir`, `Dspr`, `Qb`, `Ssurf`/`Dissurf`/`DISSU`, `Ubot`, `Xp`, `Yp`, `Botlev`, `Windv_x`/`Windv_y`). Note that total dissipation (`Dissip`) is intentionally **not** aliased to surf-zone breaking (`dissurf`).

### Step 2: Export to `SWG-VIZ/1` JSON + 16-Bit PNG Texture Pack

**Single stationary run (native grid resolution):**

```bash
PYTHONPATH=tools python3 -B -m swg_viz export \
  --mat wavefield.mat \
  --spec offshore.spc \
  --input INPUT \
  --id swell_case \
  --label "Peak Swell Event" \
  --out viz/scene.json \
  --textures-dir viz/textures
```

**Resampled WebGPU / game-engine grid (`--out-nx`, `--out-ny`) + multi-scenario bundle (`--case`):**

```bash
PYTHONPATH=tools python3 -B -m swg_viz export \
  --case "mat=low_tide.mat,spec=low_tide.spc,input=INPUT_low,id=low_tide,label=Low Tide" \
  --case "mat=high_tide.mat,spec=high_tide.spc,input=INPUT_high,id=high_tide,label=High Tide" \
  --out-nx 256 --out-ny 256 \
  --out viz/multi_tide.json \
  --textures-dir viz/textures_multi
```

**Nonstationary multi-frame `.mat` (auto-expands all timestamps into ordered scenarios and matches `TIME` blocks in `--spec` by timestamp):**

```bash
PYTHONPATH=tools python3 -B -m swg_viz export \
  --mat nonstat_run.mat \
  --spec nonstat_buoy.spc \
  --input INPUT \
  --out viz/timeseries.json \
  --textures-dir viz/textures_ts
# Or select a single frame (preserving exact timestamp alignment with --spec): --frame 20250101_030000 / --frame 3
```

**Supported grid scope & fail-closed checks:**
- **Axis-aligned regular Cartesian grids only (`LAYOUT 3`):** `Xp` must increase strictly West→East (`+i`) and `Yp` must increase strictly South→North (`+j`) with uniform spacing. Reversed rows (`LAYOUT 1`), rotated `CGRID` (`alpc != 0`), swapped axes, stretched/curvilinear/unstructured grids, and `COORD SPHERICAL` (degree coordinates) are **refused fail-closed**.
- **Orientation verification (`Xp`/`Yp` or exact `BLOCK` match):** include `XP YP` in your `BLOCK` directive whenever possible so `.mat` directly proves row orientation and coordinates. When `Xp`/`Yp` are omitted from `.mat`, `--input <INPUT>` is **required** and its resolved `BLOCK 'COMPGRID' NOHEAD '<file>.mat' LAYOUT 3` path must match the exported `.mat` file exactly (`os.path.realpath`, no basename fallback); otherwise export refuses fail-closed so row-reversed `LAYOUT 1` files can never be silently misoriented.
- **Geometry inference:** determined from `Xp`/`Yp` in `.mat` (preferred), or from `CGRID`/`GRID` in `--input` (or explicit CLI `--dx`/`--dy`/`--lx`/`--ly` paired with an `--input` whose `BLOCK` proves `LAYOUT 3`). Origin/extent/spacing conflicts across sources or scenarios (bounded by float32 coordinate precision and `<= 5%` of one cell) fail closed.
- **Bathymetry & water-level requirements:** supplied via `--bottom` (validated node-exact against `INPGRID BOTTOM` when present and cross-verified against every scenario's `Botlev`/`Depth` on wet cells; `--idla` `1|3|4` defaults to `READINP BOTTOM` — SWAN default `1` — or must be passed explicitly when `.mat` lacks `Botlev`/`Depth`), `Botlev` in `.mat`, or derived from `Depth - wlev` across wet cells. Missing bathymetry, spatially varying `INP[GRID]`/`READ[INP]` `WL*` (`WLEV`), spatially varying `Watlev`, finite `Watlev` disagreeing with either `INPUT` `SET LEVEL` or a CLI `--wlev` override (checked independently), or active `INCLUDE` (`INCL*`) directives before `STOP` fail closed.
- **Cross-scenario compatibility:** multi-scenario bundles verify identical grid geometry, compatible static bathymetry, and matching direction convention (`NAUTICAL` vs `CARTESIAN`) across every scenario, refusing conflicts fail-closed.
- **Built-in self-validation:** `export` automatically validates the emitted JSON (and texture pack when `--textures-dir` is set) before exiting `0`.

### Step 3: Validate Strictly Before Loading in an Engine

```bash
PYTHONPATH=tools python3 -B -m swg_viz validate \
  viz/scene.json \
  --textures-dir viz/textures \
  --max-bytes 4194304
```

The validator enforces strict finite JSON (rejecting `NaN`/`Infinity` and duplicate keys), exact per-field `dtype`/`units`/binary masks, direction-convention consistency, independent re-integration of spectral `Hs`, `Tp`, `pk_dir_deg`, and `dtheta_deg` from `energy_f32_b64`, full `textures_manifest.json` parity (`grid`, `conventions`, `uv_mapping`, exact required map set, channel ranges), PNG CRCs with zero metadata chunks, pixel-by-pixel PNG parity against the JSON fields, and byte-exact `.f32` spectrum parity.

---

## 4. `SWG-VIZ/1` Schema, Physics Formulas & Conventions

### 4.1 Quantized Buffer Encoding

Every 2D grid in `static` and `scenarios[k].fields` is stored in row-major order `[j * nx + i]` (`i = 0..nx-1` West → East `+x`, `j = 0..ny-1` South → North `+y`) as a little-endian `uint16` or `uint8` base64 buffer with exact linear quantization bounds:

```json
{
  "dtype": "uint16",
  "min": 0.0,
  "max": 3.42,
  "units": "m",
  "b64": "..."
}
```

**Exact decode formula:**

$$
\mathrm{val} = \min + \frac{\mathrm{raw}}{\mathrm{maxInt}} \cdot (\max - \min), \qquad \mathrm{maxInt} = \begin{cases} 65535 & (\texttt{uint16}) \\ 255 & (\texttt{uint8}) \end{cases}
$$

### 4.2 Core vs Optional Fields

| Section | Field | Type | Units | Requirement | Meaning |
|---|---|---|---|---|---|
| `static` | `land_mask` | `uint8` | `0=ocean,1=land` | Required | Binary `{0, 1}` mask (`1` = dry across all scenarios / excluded) |
| `static` | `bathymetry_m` | `uint16` | `m` | Required | Static seabed depth below local MSL (positive down; `0` on land) |
| `static` | `bed_slope` | `uint16` | `tan(beta)` | Required | Local seabed slope $\tan\beta = \|\nabla h\|$ (wet-only differences) |
| `fields` | `wet_mask` | `uint8` | `0=dry,1=wet` | Required | Binary `{0, 1}` mask (`Depth > 0` and `Depth >= depmin_m` and finite `Hsig`) |
| `fields` | `hs` | `uint16` | `m` | Required | Significant wave height $H_s$ (`m`) |
| `fields` | `tp` | `uint16` | `s` | Optional | Peak wave period $T_p$ (`s`, from `RTpeak` / `TPsmoo`) |
| `fields` | `tm01`, `tm02` | `uint16` | `s` | Optional | Mean wave periods $T_{m01}, T_{m02}$ (`s`) |
| `fields` | `dir_deg` | `uint16` | `deg_naut_from` \| `deg_cart_toward` | Optional | Mean/peak wave direction strictly in $[0, 360)^\circ$ (periodic quantization) |
| `fields` | `dspr_deg` | `uint16` | `deg` | Optional | Directional spreading (`deg`) |
| `fields` | `qb` | `uint8` | `fraction_0_1` | Optional | Fraction of breaking waves $Q_b \in [0, 1]$ |
| `fields` | `dissurf` | `uint16` | `m^2/s` \| `W/m^2` | Optional | Surf-zone breaking dissipation (`Ssurf`/`Dissurf`, never total `Dissip`) |
| `fields` | `iribarren` | `uint16` | `dimensionless` | Derived | Iribarren surf-similarity index $\xi$ (computed when `hs` & `tp` exist) |
| `fields` | `ubot` | `uint16` | `m/s` | Optional | RMS bottom orbital velocity $U_{\mathrm{bot}}$ (`m/s`) |

Summary breaking counts (`breaking_cells`, `iribarren_breaking_median`, `iribarren_breaking_p95`) are emitted **only** when `qb` or `dissurf` is present, using unit-consistent breaking thresholds (`qb > 0.01`, `dissurf > 1e-4 m^2/s` for `INRHOG=0`, or `dissurf > 1e-4 * rho * grav W/m^2` for `INRHOG=1`).

### 4.3 Direction Conventions (`NAUTICAL` vs `CARTESIAN`)

`conventions.dir_convention` records the exact SWAN convention (`SET NAUTICAL` vs SWAN default `CARTESIAN`, overridable via `--dir-convention` when consistent with `INPUT` and `SPEC2D`):

| Convention | Angle Definition | Unit Propagation Vector $(\mathrm{prop}_x, \mathrm{prop}_y)$ in East $(+x)$, North $(+y)$ |
|---|---|---|
| **`NAUTICAL`** | Degrees clockwise from North — direction waves come **FROM** | $\mathrm{prop}_x = -\sin(\theta), \quad \mathrm{prop}_y = -\cos(\theta)$ |
| **`CARTESIAN`** | Degrees counter-clockwise from $+x$ East — direction waves travel **TOWARD** | $\mathrm{prop}_x = \cos(\theta), \quad \mathrm{prop}_y = \sin(\theta)$ |

During resampling (`--out-nx`/`--out-ny`), directional fields are interpolated via unit vectors $(\sin\theta, \cos\theta)$ so waves straddling $359^\circ$ and $1^\circ$ interpolate cleanly through $0^\circ$, **never** through $180^\circ$.

### 4.4 Wet Mask (`depmin`), Bed Slope & Iribarren Surf-Similarity Index ($\xi$)

- **Depth threshold (`depmin`):** Each scenario enforces `Depth > 0` and `Depth >= depmin_m` (`--depmin`, `SET DEPMIN`, or SWAN default `0.05 m`) **before** constructing `wet_mask` or computing any finite differences.
- **Static vs varying-tide wet-only slope policy:**
  - `static.land_mask` marks cells dry across all scenarios (`land_mask == 1`, excluding dry/land/dike `Botlev` cells and `--bottom` exclusions so dry cliffs never pollute coastal finite differences).
  - `static.bed_slope` computes $|\nabla h|$ using strictly wet-only central/one-sided finite differences across the union of wet cells across scenarios.
  - Per-scenario `fields.iribarren` ($\xi$) uses **each scenario's own `wet_mask` stencil** so intertidal shelves that go dry at low tide never pollute coastal slope or $\xi$ on adjacent wet cells.

Whenever both $H_s$ and $T_p$ are present:

$$
L_0 = \frac{g \, T_p^2}{2\pi} \quad (g = 9.80665\;\mathrm{m/s^2}), \qquad \xi = \min\!\left(\frac{\tan\beta_{\mathrm{wet}}}{\sqrt{H_s / L_0}},\; 10.0\right)
$$

set to `0.0` wherever dry, $H_s \le 0.05\;\mathrm{m}$, or $T_p \le 1.0\;\mathrm{s}$. Shaders can map $\xi$ directly to breaker morphology:

| Iribarren Range | Breaker Type | Visual Shader Cue |
|---|---|---|
| $\xi < 0.5$ | **Spilling** | Wide, gradual whitewater foam bore across gentle beach slopes |
| $0.5 \le \xi \le 3.3$ | **Plunging** | Steep curling crest / pitching lip and intense localized splash foam |
| $\xi > 3.3$ | **Surging / Collapsing** | Steep shoreline surge / reflective run-up on cliffs or seawalls |

### 4.5 2D Directional Spectrum (`spectrum_2d`)

When `--spec <file.spc>` is provided (`SPECOUT SPEC2D`, supporting `AFREQ`/`RFREQ`, `NDIR`/`CDIR`, `FACTOR`/`ZERO`/`NODATA`, multi-location `--spec-loc`, and multi-time timestamp alignment or explicit `--spec-time`):

- Requires $n_f \ge 2$ strictly increasing positive frequencies and $n_\theta \ge 2$ uniformly spaced directions (automatically distinguishing **full circles** from **open directional sectors** via the closing gap rather than assuming $360^\circ / n_\theta$).
- Accepts only SWAN variance density (`VaDens`, `m2/Hz/degr`) or energy density (`EnDens`, `J/m2/Hz/degr`, scaled by `SET RHO`/`SET GRAV` from `--input` — SWAN defaults `1025.0 kg/m³` and `9.81 m/s²` — or explicit `--rho`/`--grav`; refused fail-closed if scaling constants are unspecified). Non-finite, negative, or exception bins inside `FACTOR` blocks are refused fail-closed.
- Embeds `energy_f32_b64` (`float32[nf, ndir]` row-major `[f_idx * ndir + dir_idx]`), `freqs_hz`, `dirs_deg`, `dtheta_deg`, `freq_type`, `dir_convention`, `quantity`, `units`, and verified integrated scalars $H_s = 4\sqrt{m_0}$ (`hs_from_spec_m`), `tp_from_spec_s`, and `pk_dir_deg` (wrapped strictly into $[0, 360)$ after rounding).

---

## 5. Lossless 16-Bit PNG Texture Pack (`--textures-dir`)

Passing `--textures-dir <dir>` writes engine-ready lossless PNG textures (zero metadata chunks) plus `textures_manifest.json`. Always resolve per-scenario filenames via `textures_manifest.json` (`scenarios[k].maps.<name>.file` and `scenarios[k].spectrum_2d_f32.file`) because scenario IDs containing special characters or duplicates are sanitized/suffixed into `file_prefix`:

| Manifest Key | Default Filename Pattern | Format | Channels & Normalization |
|---|---|---|---|
| `static.land_mask` | `static_land_mask_u8.png` | 8-bit gray | `0` = ocean, `255` = land |
| `static.bathymetry_m` | `static_bathymetry_u16.png` | 16-bit gray | Linear `[min, max]` metres positive down |
| `static.bed_slope` | `static_bed_slope_u16.png` | 16-bit gray | Linear `[min, max]` $\tan\beta$ |
| `maps.wet_mask` | `<file_prefix>_wet_mask_u8.png` | 8-bit gray | `0` = dry, `255` = wet |
| `maps.hs` | `<file_prefix>_hs_u16.png` | 16-bit gray | Linear `[0, max]` $H_s$ (`m`) |
| `maps.tp` | `<file_prefix>_tp_u16.png` | 16-bit gray | Linear `[0, max]` $T_p$ (`s`, if present) |
| `maps.dir_sincos` | `<file_prefix>_dir_sincos_rgb16.png` | 16-bit RGB | `R = 0.5 + 0.5*sin(dir)`, `G = 0.5 + 0.5*cos(dir)` (dry = neutral `32768,32768`), `B = dspr` (if `Dir` present) |
| `maps.breaking` | `<file_prefix>_breaking_rgb16.png` | 16-bit RGB | `R = qb [0,1]`, `G = dissurf`, `B = iribarren` (if any breaking field present) |
| `maps.ubot` | `<file_prefix>_ubot_u16.png` | 16-bit gray | Linear `[0, max]` $U_{\mathrm{bot}}$ (`m/s`, if present) |
| `spectrum_2d_f32` | `<file_prefix>_spectrum_2d.f32` | raw `float32` LE | `float32[nf, ndir]` binary spectrum (if `--spec` present) |
| *(manifest)* | `textures_manifest.json` | strict JSON | Exact world bounds, `row_order`, texel-center `uv_mapping`, channel `[min, max]` |

### North-Up PNG Row Convention & Exact Texel-Center UV Mapping

All PNGs are stored **top-down, North-up**:
- **PNG row `0` (top)** = grid row `j = ny - 1` ($y = y_0 + L_y$, North)
- **PNG row `ny - 1` (bottom)** = grid row `j = 0` ($y = y_0$, South)
- **PNG column `0..nx-1` (left → right)** = grid column `i = 0..nx-1` ($x_0 \to x_0 + L_x$, West → East)

Because SWAN grid vertices $i \in \{0, \dots, n_x-1\}$ and $j \in \{0, \dots, n_y-1\}$ map to **texel centers** $(i + 0.5)/n_x$ and $(j + 0.5)/n_y$ under hardware bilinear sampling (rather than texture outer edges `0` and `1`), define normalized domain coordinates $t_x = (x - x_0)/L_x$ and $t_y = (y - y_0)/L_y$:

| 3D Engine / API | UV Origin | Exact Texel-Center $(u, v)$ Mapping |
|---|---|---|
| **Unreal Engine 5, WebGPU, Direct3D, Godot** | Top-Left `(0, 0)` | `u = (0.5 + (nx - 1) * tx) / nx`, `v = (0.5 + (ny - 1) * (1.0 - ty)) / ny` |
| **Blender, OpenGL, Unity** | Bottom-Left `(0, 0)` | `u = (0.5 + (nx - 1) * tx) / nx`, `v = (0.5 + (ny - 1) * ty) / ny` |

> **Dry-texel gating for `dir_sincos`:** Dry texels store neutral `RG = (32768, 32768)` ($\sin = 0, \cos = 0$). Always gate direction sampling with `wet_mask > 0.5` in shaders so dry or shoreline-border texels never produce undefined direction vectors.

---

## 6. Engine Integration Recipes

### 6.1 WebGPU / JavaScript (`SWG-VIZ/1` JSON)

```javascript
function decodeQuantField(field) {
  const bin = atob(field.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const is16 = field.dtype === "uint16";
  const raw = is16 ? new Uint16Array(bytes.buffer) : bytes;
  const scale = (field.max - field.min) / (is16 ? 65535.0 : 255.0);
  const out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = field.min + raw[i] * scale;
  return out; // row-major [j * nx + i], j=0 South -> ny-1 North
}

// Texel-center UV helper for WebGPU top-left textures uploaded north-up:
// tx = (x - grid.x0_m) / grid.lx_m;  ty = (y - grid.y0_m) / grid.ly_m;
// u = (0.5 + (grid.nx - 1) * tx) / grid.nx;
// v = (0.5 + (grid.ny - 1) * (1.0 - ty)) / grid.ny;
// In WGSL (NAUTICAL): prop = vec2f(-sin(dirRad), -cos(dirRad));
// In WGSL (CARTESIAN): prop = vec2f(cos(dirRad), sin(dirRad));
```

### 6.2 Blender (Shader / Geometry Nodes with 16-Bit PNG Pack)

1. Read actual filenames and `[min, max]` decode ranges from `textures_manifest.json` (`scenarios[k].maps.<name>.file`).
2. Set every imported SWG-VIZ PNG Image Texture node's **Color Space** to **`Non-Color`** (linear, no sRGB curve) and **Extension** to **`Extend`**.
3. Map world position $(x, y)$ on a plane of size `(lx_m, ly_m)` using exact bottom-left texel-center UVs:
   `tx = (x - x0_m) / lx_m`, `ty = (y - y0_m) / ly_m`,
   `u = (0.5 + (nx - 1) * tx) / nx`, `v = (0.5 + (ny - 1) * ty) / ny`.
4. In Geometry Nodes, displace the seabed downward by `bathymetry_m = min + gray * (max - min)`, masking dry terrain where `static_land_mask_u8.png > 0.5`.
5. In the Water Shader, gate direction sampling from `maps.dir_sincos.file` with `maps.wet_mask.file > 0.5` and split `maps.breaking.file` with **Separate Color** (`R = qb`, `G = dissurf`, `B = iribarren`).

### 6.3 Unreal Engine 5 (Material / HLSL Custom Node)

Look up per-scenario filenames and `[min, max]` ranges in `textures_manifest.json`. Import all 16-bit PNGs with **`sRGB = False`**, **`Compression Settings = UserInterface2D` or `VectorDisplacementmap`** (lossless 16-bit without DXT block artifacts), and **`Address X/Y = Clamp`**. Sample using top-left texel-center UVs:

```hlsl
// World-to-texel-center UV (top-left origin, north-up PNGs):
float tx = saturate((WorldXY.x - GridX0) / GridLx);
float ty = saturate((WorldXY.y - GridY0) / GridLy);
float2 uv = float2((0.5 + (Nx - 1.0) * tx) / Nx,
                   (0.5 + (Ny - 1.0) * (1.0 - ty)) / Ny);

// Inputs sampled at uv: WetMask (R8), DirSinCosTex (RGB16), BreakingTex (RGB16)
float isWet = step(0.5, WetMask);
float2 sc = float2(2.0 * DirSinCosTex.r - 1.0, 2.0 * DirSinCosTex.g - 1.0);
float scLen = length(sc);
// Gate neutral dry RG=(32768,32768) where scLen ~ 0:
float2 scUnit = (isWet > 0.5 && scLen > 1e-3) ? (sc / scLen) : float2(0.0, 0.0);

// Unit propagation vector in local East(+x), North(+y):
float2 propDir = (IsNautical > 0.5) ? float2(-scUnit.x, -scUnit.y)
                                    : float2( scUnit.y,  scUnit.x);

// Unpack breaking intensity & breaker regime (Iribarren xi):
float qb        = BreakingTex.r * isWet;
float dissurf   = lerp(DisMin, DisMax, BreakingTex.g) * isWet;
float iribarren = lerp(XiMin,  XiMax,  BreakingTex.b) * isWet;
float plungeMask = smoothstep(0.5, 1.5, iribarren) * smoothstep(0.02, 0.25, qb);
```

---

## 7. Scope & Safety Guarantees

- **Zero Solver Impact:** `swg_viz` is an offline post-processing bridge; it never alters `libswg`, `swangpu`, `swg-serve`, `features.yaml`, or bit-exact SWAN 41.51 parity.
- **Fail-Closed Validation:** Both `export` (via built-in self-validation) and `validate` refuse missing/unsupported grid layouts, non-finite JSON constants (`NaN`/`Infinity`), duplicate keys, out-of-range angles, invalid spectra, cross-scenario mismatches, and corrupted or pixel-mismatched PNGs / `.f32` payloads.
- **Zero External Dependencies:** Runs under pure Python 3 standard library (`python3 -B`) on Linux, macOS, and Windows.
