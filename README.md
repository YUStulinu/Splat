# Splat

**3D Gaussian splatting from scratch:** you film an object, and you get a 3D scene you can turn around in real time in the browser.

- Camera poses come from COLMAP.
- The differentiable rasterizer is my own CUDA code, forward and backward. There is no PyTorch: the loss, Adam, densification and pruning are mine too.
- The trained Gaussians open in a WebGL2 viewer that runs on desktops and phones.
- The rasterizer also plugs into [Anvil](https://github.com/YUStulinu/Anvil), my deep-learning framework, as an autograd operation, so the same reconstruction can be trained with Anvil's tensors and optimizer.

![A museum exhibit filmed in a synthetic capture, isolated from its room and shown in the browser viewer](docs/images/exhibit_view.jpg)

*An exhibit reconstructed from a 6-second "phone video", cut out of its room with `splat export --crop`. The browser viewer shows it in real time. The file is 2.5 MB and ships with the repository as the viewer's demo.*

## Results

### Tanks and Temples

The scenes are the standard benchmark of 3D Gaussian splatting: the COLMAP reconstructions prepared by the paper's authors, the same 30k-iteration schedule, and every 8th image held out for testing.

| scene | PSNR ↑ | SSIM ↑ | Gaussians | training time (RTX 2060 laptop) | paper (Kerbl et al. 2023): PSNR / SSIM |
|---|---:|---:|---:|---:|---:|
| Truck | **25.43** | **0.883** | 2.55 M | 30 min | 25.19 / 0.879 |
| Train | **22.24** | **0.817** | 1.09 M | 25 min | 21.10 / 0.802 |
| average | **23.84** | **0.850** | | | 23.14 / 0.841 |

At 7k iterations (the paper's quick setting), Truck reaches 23.83 dB in 4.4 minutes.

![Held-out views of Truck: the photographs (left) and the renders (right)](docs/images/truck_compare.jpg)

*Truck, test views never seen in training: the photograph on the left, the render on the right.*

![Train, test views](docs/images/train_compare.jpg)

The model renders at **56 fps** at 979×546 in the trainer's rasterizer (17.8 ms for 2.55 M Gaussians). In the browser viewer, all 2.55 M Gaussians turn at about 70 fps at 1024×768 on the same GPU:

![Truck in the WebGL2 viewer](docs/images/truck_view.jpg)

![Training curves](docs/images/training_curves.png)

*The loss jumps at every opacity reset (every 3000 iterations), and the number of Gaussians drops there as transparent ones are pruned. Densification stops at 15k.*

### From a video to a 3D exhibit

I have no phone here, so the "phone video" is synthetic, made with my path tracer [Photon](https://github.com/YUStulinu/Photon) ([scripts/make_test_video.py](scripts/make_test_video.py)):
- the subject is the Khronos FlightHelmet, standing on a plinth in a small museum room ([scripts/make_museum_scene.py](scripts/make_museum_scene.py));
- the camera makes one hand-held turn around it, with drifting height, distance and aim: 180 frames at 960×540, path traced.

Because the footage is synthetic, the true camera path is known, so the pose estimates can be checked too.

![Frames of the capture](docs/images/museum_video_frames.jpg)

`python scripts/reconstruct.py data/museum_video.mp4 --name museum --eval`:

| stage | result | time |
|---|---|---:|
| frame selection | 150 sharpest frames of the 180 | 2 s |
| COLMAP features + exhaustive matching + mapping | **all 150 frames registered**, 27,035 points | 9 min |
| pose accuracy (against the true path, after a similarity alignment) | camera centers off by **2.0 mm** on average (5.0 max) on a 1.45 m orbit | |
| training, 30k iterations | **PSNR 32.29, SSIM 0.886** on 19 held-out frames, 476k Gaussians | 10.6 min |
| export | 32 MB for the room, **2.5 MB** for the exhibit alone | |

![Museum capture, held-out frames: path-traced frame (left) and render (right)](docs/images/museum_compare.jpg)

The renders are even cleaner than the frames: the Monte Carlo noise differs from frame to frame, so the Gaussians average it out.

**Why the room matters.** A first version filmed the helmet floating in an HDR environment. COLMAP registered only 15 of 150 frames, because the environment is at infinity and gives no parallax. Real captures always have their surroundings, so the test scene has them too: the floor, the walls and the pictures are what structure-from-motion locks onto. The exhibit is cut out afterwards (`--exhibit`, a sphere around the point all the cameras look at).

![The whole room in the viewer](docs/images/museum_view.jpg)

### Speed of the CUDA kernels

`splat bench` on the final Truck model (2.55 M Gaussians, 979×546), per training step:

| stage | time |
|---|---:|
| preprocess (projection, covariance, SH, tiles) | 2.5 ms |
| sort of the 4.5 M (Gaussian, tile) pairs | 4.1 ms |
| render | 7.5 ms |
| L1 + SSIM and its gradient | 1.9 ms |
| render backward | 18.0 ms |
| preprocess backward | 9.3 ms |

Two optimizations measured with the same benchmark:
- **Preprocess backward: 29.2 → 9.3 ms (3.1×).** Staging the 48 SH coefficients per Gaussian through shared memory makes the global reads and writes coalesced; before, each thread had its own 192-byte stride.
- **Render backward: 25.7 → 17.5 ms (1.5×).** The gradients are reduced across each warp before one atomic add, instead of 32 atomics on the same address.


## How it works

```
video ─► sharpest frames ─► COLMAP (SIFT, matching, mapping, undistortion) ─► posed pinhole images + sparse points
                                                                                        │
                       ┌──────────────────────── splat train (C++ / CUDA) ◄──────────────┘
                       │  one Gaussian per point ─► 30k steps: render ─► L1 + D-SSIM ─► backward ─► Adam
                       │                            densify / prune every 100 steps, reset opacity every 3000
                       ▼
               point_cloud.ply ─► splat export ─► .splatw (4x smaller) ─► WebGL2 viewer
```

### The rasterizer

Each Gaussian has a mean, a rotation (quaternion), a scale, an opacity and a view-dependent color given by spherical harmonics up to degree 3 (48 coefficients). Rendering an image follows Kerbl et al. (SIGGRAPH 2023), in [src/raster](src/raster):

1. **Preprocess**, one thread per Gaussian:
   - the 3D covariance Σ = R S Sᵀ Rᵀ;
   - its projection Σ' = J W Σ Wᵀ Jᵀ + 0.3 I, the EWA approximation with a low-pass filter. The Jacobian is clamped at 1.3× the field of view, as in the reference implementation;
   - the conic Σ'⁻¹;
   - a 3σ screen radius and the 16×16 tiles it covers;
   - the color, from the SH evaluated in the viewing direction.
2. **Sort.** Each Gaussian emits one 64-bit key per tile it touches, with the tile index in the high bits and the depth in the low bits. A CUB radix sort then orders all (Gaussian, tile) pairs by tile and, within a tile, front to back.
3. **Blend.** One thread block per tile walks its list, loading Gaussians into shared memory in batches of 256. It alpha-blends them front to back until every pixel's transmittance drops below 10⁻⁴.
4. **Backward.**
   - The same lists are walked back to front, recovering the transmittance by division and the color accumulated behind each Gaussian.
   - The gradients of the 2D mean, conic, opacity and color are summed across each warp and added with one atomic per warp. All 32 threads of a warp process the same Gaussian at the same step, so this replaces 32 atomics.
   - Then, per Gaussian, the chain rule runs back through the conic inverse, the projection (including the clamp), Σ = R S Sᵀ Rᵀ, the quaternion normalization, the exponential of the scales, the sigmoid of the opacity, and the SH. The SH backward includes the gradient of the view direction with respect to the mean.

**The math is written only once.** All per-Gaussian math lives in one header, [gaussian.h](src/raster/gaussian.h), templated on the scalar type. The CUDA kernels compile it in `float`. A plain CPU rasterizer, [reference.h](src/raster/reference.h), compiles it in `double`. The tests use this to verify the gradients twice:
- the analytic gradients agree with central finite differences of the double-precision forward pass;
- the CUDA kernels agree with the double-precision reference.

### The loss and the optimizer

- **Loss.** L = 0.8·L1 + 0.2·(1 − SSIM), with SSIM over 11×11 Gaussian windows, as in the paper ([src/train/loss.cu](src/train/loss.cu)). The SSIM gradient is analytic. S depends on the image x through the local moments μₓ, E[x²] and E[xy], so dS/dx = G∗∂S/∂μₓ + 2x·(G∗∂S/∂E[x²]) + y·(G∗∂S/∂E[xy]). That costs two more separable blurs.
- **Adam.** Per-parameter learning rates follow the reference: the means' rate decays exponentially from 1.6·10⁻⁴ to 1.6·10⁻⁶ times the scene extent, and the higher SH bands get 1/20 of the rate of the DC term.
- **Densification** ([model.cu](src/train/model.cu)) runs every 100 iterations until 15k, driven by the average screen-space gradient of each Gaussian:
  - a small Gaussian with a high gradient is cloned;
  - a large one is split into two samples drawn from it, with scales divided by 1.6;
  - nearly transparent Gaussians, and (after the first opacity reset) Gaussians larger than 10% of the scene, are removed;
  - every 3000 iterations the opacities are reset to at most 0.01.

  The new set is built on the GPU with a scan and a scatter, one array at a time, so densifying needs memory for a single extra array rather than a second copy of the model. That matters on a 6 GB GPU.
- **SH degree.** It is raised every 1000 iterations, up to 3.

**One deliberate departure from the paper's text, matching its code.** The paper also prunes Gaussians that are too large on screen (more than 20 px). The reference code, however, resets the screen-size statistic (in `densification_postfix`) before it prunes, so that rule never fires there. When I applied it, the training lost ~30% of its Gaussians at iteration 3000 and never recovered: test PSNR at 7k dropped from 23.9 to 19.1. It is off by default (`DensifyOptions::max_screen_size`).

### The capture pipeline

[scripts/reconstruct.py](scripts/reconstruct.py) goes from a phone video to the viewer:

1. **Frames.** It keeps the sharpest frame (variance of the Laplacian) of each window of the video, which skips motion blur.
2. **COLMAP.** SIFT on the GPU, then exhaustive matching (sequential for long videos), incremental mapping, and undistortion to a pinhole camera (`OPENCV` model for phones).
3. **Training.** `splat train` on the undistorted images.
4. **Publishing.** The model is exported to `.splatw` and listed in `web/models/index.json`.

### The viewer

The viewer ([web/](web/)) is plain WebGL2 with no dependencies:
- **Data.** The Gaussians are stored in textures: position, opacity and 3D covariance as float32, and SH as half floats.
- **Projection.** The vertex shader projects each Gaussian the same way as the trainer: Jacobian with the same clamp, the 0.3 px² filter, 3σ quads, opacity capped at 0.99. It also evaluates the SH up to degree 3 in the current viewing direction.
- **Blending.** Back to front, premultiplied. A Web Worker re-sorts the Gaussians (16-bit counting sort on view depth) when the camera turns, without blocking the frame loop.
- **Formats.** It reads the reference PLY (so it also opens models from other 3DGS trainers), the `.splat` format, and its own `.splatw`. A `.splatw` keeps positions in float32 and quantizes the rest to 8 bits, so a 382 MB PLY becomes 105 MB.
- **Controls.** Orbit, pan and zoom with the mouse or touch, WASD/QE flying, and jumping between the dataset's cameras.
- **Phones.** On GPUs whose texture size is too small for the full SH, it lowers the SH degree automatically.

### Anvil

[python/splat_anvil](python/splat_anvil) wraps the rasterizer and the loss as `anvil.autograd.Function`s, which call a C API ([src/capi](src/capi/splat_capi.cu)) with the device pointers of Anvil's CuPy arrays. [python/train_anvil.py](python/train_anvil.py) trains a scene with:
- Anvil `Parameter`s and autograd;
- one Anvil `AdamW` per parameter group (each group has its own learning rate);
- densification on the CuPy arrays between steps, rebuilding the optimizers and keeping the Adam moments of the surviving Gaussians.

**Result.** Truck, 7k iterations, same schedule, on Anvil and natively:

| | PSNR | SSIM | Gaussians | time |
|---|---:|---:|---:|---:|
| `splat train` (C++) | 23.83 | 0.850 | 1.52 M | 266 s |
| `train_anvil.py` (Anvil autograd + AdamW) | 23.77 | 0.850 | 1.54 M | 372 s |

**Same quality, 1.4× the time.** The extra time is the Python side: copies through CuPy, Anvil's per-optimizer gradient norms, and rebuilding the optimizers at each densification.

**Two problems this run found.** Both concern memory on a 6 GB GPU under Windows:
- **Parameter cycles.** Anvil's `Parameter` and `FlatParameters` reference each other, so the old optimizers survived each densification until the cycle collector ran. The fix breaks the cycle explicitly.
- **Silent paging.** CuPy's pool kept blocks of every old size. When memory runs out, the WDDM driver does not fail: it pages GPU memory to the host, and training slows down 10×. The fix caps the pool.


## Tests

`splat_tests` (C++, 15 tests) and `web/test/loaders.test.mjs` (Node):

- **Rasterizer gradients against finite differences.** All 59 parameters per Gaussian, on four camera setups and SH degrees 0–3. Checked values: 1,876, of which 1,872 are nonzero. Mismatches: 0. Worst relative error: 2·10⁻⁵. A separate case (138 more values) covers Gaussians outside the clamp range of the projection.
- **CUDA rasterizer against the double-precision reference.** Scenes of 40, 300 and 3,000 Gaussians at odd image sizes. Mean image difference: 10⁻⁷. Relative error of every gradient group: ~10⁻⁶.
- **Loss.** SSIM and the loss equal a direct window-by-window implementation to 7 digits, and the gradient matches finite differences (worst relative error 5·10⁻⁷).
- **Optimizer and densification.**
  - Adam equals a reference implementation.
  - The densification rules are checked on constructed cases: clone, split (with the children sampled from the parent and scaled by 1/1.6), prune, the cap on the number of Gaussians, and no size-based pruning before the first reset.
- **End to end.** A random scene of 3,000 Gaussians is rendered from 48 views. Training starts from 1,000 random points and must reach more than 26 dB PSNR on held-out views; it reaches 27.3 dB in 9 s.
- **Data.**
  - COLMAP binary and text formats round trip, including names with spaces;
  - pose conventions;
  - the real Truck reconstruction (every registered camera sees most of the points in front of it);
  - PLY round trip at SH degrees 1 and 3, and `.splatw` within its quantization error;
  - nearest neighbors against brute force on a clustered cloud with outliers.
- **Viewer loaders.** The JS loaders read byte-for-byte PLY and `.splatw` files built from the format descriptions.

CI (GitHub Actions) has three jobs:
- the CPU part (reference rasterizer, gradient checks, I/O) on Ubuntu and Windows;
- a compile of the CUDA code (the runners have no GPU);
- the viewer's loader test.

## Building and running

Requirements: CMake ≥ 3.24, a C++20 compiler and the CUDA toolkit (12 or 13). Without CUDA, only the CPU parts and their tests are built.

```bash
cmake -S . -B build
cmake --build build --config Release --parallel
build/Release/splat_tests -v
```

The datasets (Tanks and Temples and Deep Blending, with COLMAP poses) and COLMAP for Windows can be downloaded with:

```bash
python scripts/fetch_data.py
```

Train and evaluate (every 8th image is held out with `--eval`):

```bash
build/Release/splat train data/tandt/truck --eval --out output/truck
```

```bash
build/Release/splat eval output/truck/iteration_30000/point_cloud.ply data/tandt/truck
```

From your own video of an object to the viewer:

```bash
python scripts/reconstruct.py my_object.mp4 --name my_object
```

```bash
python -m http.server 8000
```

Then open http://localhost:8000/web/. The demo exhibit loads by default, and your own reconstructions are listed in the menu. You can also open `web/?model=...&cameras=...` for any `.ply` or `.splatw`, or drop a file on the page.

Other commands:
- `splat export <ply> <out.splatw>` makes the compact web file. Options: `--crop x,y,z,r` keeps only a sphere around an exhibit, `--min-opacity` drops faint Gaussians, `--sh-degree` lowers the SH degree.
- `splat render` writes the dataset's views as PNG.
- `splat bench` times the forward, loss and backward passes (`SPLAT_PROFILE=1` breaks them down per stage).
- `--max-gaussians` caps the model for small GPUs.

Training on Anvil (with Anvil's environment, which has CuPy):

```bash
../Anvil/.venv/Scripts/python python/train_anvil.py data/tandt/truck --iters 7000 --eval
```

## Layout

```
src/raster    per-Gaussian math (templated), CPU reference rasterizer, CUDA rasterizer
src/train     loss (L1 + SSIM), the trainable model (Adam, densification), the training loop
src/data      COLMAP reader/writer, datasets, images
src/io        PLY, the .splatw web format, initialization from SfM points
src/capi      C API for Python
src/app       the splat command
python        the Anvil integration
web           the WebGL2 viewer
scripts       capture pipeline, synthetic test captures, downloads, figures
tests         C++ tests (gradient checks, GPU against reference, I/O, training)
```

## Limitations

- **No LPIPS.** It needs a pretrained VGG/AlexNet; the metrics here are PSNR and SSIM.
- **Speed.** A 30k-iteration training of a Tanks and Temples scene takes 25–30 minutes on an RTX 2060 laptop GPU, with Gaussian counts kept within 6 GB.
- **No anti-aliasing (Mip-Splatting) and no exposure compensation.** Phone captures with strong auto-exposure changes will show it.

## References

- Kerbl, Kopanas, Leimkühler, Drettakis, *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- Zwicker, Pfister, van Baar, Gross, *EWA Splatting*, IEEE TVCG 2002.
- Schönberger, Frahm, *Structure-from-Motion Revisited*, CVPR 2016 (COLMAP).
- Wang, Bovik, Sheikh, Simoncelli, *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE TIP 2004.
- Knapitsch et al., *Tanks and Temples*, SIGGRAPH 2017; Hedman et al., *Deep Blending*, SIGGRAPH Asia 2018.

## License

MIT. The datasets, COLMAP, and the FlightHelmet model used in the synthetic capture (Khronos glTF sample assets) have their own licenses and are not part of this repository.

---

[Commit history](https://github.com/YUStulinu/Splat/commits/main/) · [Contributors](https://github.com/YUStulinu/Splat/graphs/contributors)
