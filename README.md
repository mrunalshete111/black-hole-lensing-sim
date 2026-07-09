# Relativistic Black Hole

A cinematic, physics-informed simulation of a Schwarzschild black hole featuring a relativistically beamed accretion disk and real time gravitational lensing of a procedural JWST deep-field skybox. Run it with: `python sim.py` (Requires: `pip install pygame moderngl numpy Pillow`).

---

### 🌌 The Physics (What's under the hood)
This simulation backward-ray-traces photons through curved spacetime to recreate the iconic, scientifically accurate visual of a black hole. 

* **Curved Spacetime & Lensing:** The GPU fragment shader integrates photon geodesics step-by-step using a Schwarzschild gravity approximation. Light bends around the event horizon ($r = 2M$) and the photon sphere ($r = 3M$), warping the background skybox and creating an Einstein-ring-like halo.
* **Relativistic Beaming (Doppler Shift):** The accretion disk orbits at relativistic speeds. The shader calculates the combined gravitational redshift and Doppler shift in a single covariant expression. Emission brightness scales with the Doppler factor cubed ($g^3$), producing the extreme ~60:1 brightness asymmetry between the blue-shifted approaching side and the dim, red-shifted receding side.
* **Procedural 360° Universe:** The background isn't a flat image; it's a mathematically generated equirectangular skybox featuring distant lensed galaxies, fine pinpoint stars, and bright "hero" stars with 8-point diffraction spikes (JWST style). You can watch the black hole's gravity literally bend and duplicate these stars in real-time.
* **Blandford-Znajek Jets:** Toggleable relativistic polar jets with pulsing density and helical magnetic approximations.

### 🎮 Interactive Controls
* **Left Click + Drag:** Orbit Camera
* **Mouse Wheel:** Zoom In / Out
* **Up / Down Arrows:** Increase / Decrease Black Hole Mass (dynamically scales the event horizon and photon sphere)
* **J Key:** Toggle Relativistic Polar Jets
* **S Key:** Toggle Background Stars & Lensing

### 🛠️ Tech Stack
* **Python + Pygame:** Window management and event loop.
* **ModernGL (OpenGL):** GPU-accelerated fragment shader for real-time raymarching.
* **NumPy & Pillow:** Procedural generation of the 360° equirectangular universe skybox.
