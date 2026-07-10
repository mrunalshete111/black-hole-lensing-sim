import pygame
import moderngl
import numpy as np
import sys
import time
import os
from PIL import Image

# --- Setup Window and GPU Context ---
pygame.init()
WIDTH, HEIGHT = 1000, 800
flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
pygame.display.set_mode((WIDTH, HEIGHT), flags)
pygame.display.set_caption("Cinematic Kerr Black Hole Simulation")
ctx = moderngl.create_context()

# --- Physics & Camera State ---
cam_radius = 12.0
cam_theta = 0.25
cam_phi = 0.0
black_hole_mass = 1.0
black_hole_spin = 0.85 # High spin for frame-dragging effects
jets_active = 1.0
stars_active = 1.0
is_fullscreen = False

# --- Shader Code ---
vertex_shader = """
#version 330
in vec2 in_vert;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

fragment_shader = """
#version 330
out vec4 fragColor;
uniform vec2 resolution;
uniform float time;
uniform vec3 camPos;
uniform vec3 camTarget;
uniform float mass;
uniform float spin;
uniform float hasJets;
uniform float showStars;
uniform sampler2D skybox;

#define MAX_STEPS 500
#define BASE_STEP_SIZE 0.05
#define PI 3.14159265359

// ACES Filmic Tonemapping Curve (Industry Standard)
vec3 ACESFilm(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

vec2 dirToEquirect(vec3 dir) {
    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    return vec2(u, v);
}

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
                   mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
                   mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}

vec3 temperatureToColor(float temp) {
    vec3 color = vec3(0.0);
    if (temp < 0.25) {
        color = mix(vec3(0.01, 0.0, 0.0), vec3(0.8, 0.15, 0.0), temp / 0.25);
    } else if (temp < 0.6) {
        color = mix(vec3(0.8, 0.15, 0.0), vec3(1.0, 0.6, 0.1), (temp - 0.25) / 0.35);
    } else if (temp < 0.9) {
        color = mix(vec3(1.0, 0.6, 0.1), vec3(1.0, 0.9, 0.8), (temp - 0.6) / 0.3);
    } else {
        color = mix(vec3(1.0, 0.9, 0.8), vec3(0.6, 0.8, 1.0), (temp - 0.9) / 0.1);
    }
    return color;
}

float diskDensity(vec3 p, float horizon) {
    float r = length(p.xz);
    if (r < horizon || r > 14.0 * mass) return 0.0;
    
    // Pinch disk inward, thicken outer edges
    float max_h = 0.15 * r * smoothstep(horizon, horizon * 2.0, r); 
    float h = abs(p.y);
    if (h > max_h) return 0.0;
    
    float angle = atan(p.z, p.x) - time * 1.5 * sqrt(mass / (r*r*r));
    vec3 rotP = vec3(r * cos(angle), p.y, r * sin(angle));
    float n = noise(rotP * 2.5);
    
    float vertical = smoothstep(max_h, 0.0, h);
    float radial = smoothstep(14.0 * mass, 7.0 * mass, r) * smoothstep(horizon, horizon * 1.5, r);
    
    return vertical * radial * (n * 0.9 + 0.1);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * resolution.xy) / resolution.y;
    vec3 forward = normalize(camTarget - camPos);
    vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), forward));
    vec3 up = cross(forward, right);
    vec3 rayDir = normalize(forward + uv.x * right + uv.y * up);
    
    vec3 rayPos = camPos;
    vec3 color = vec3(0.0);
    float transmittance = 1.0;
    
    // Kerr Metric dynamically shrinks the event horizon based on spin
    float horizon = mass * (1.0 + sqrt(1.0 - spin*spin));
    
    // Dithering for smooth volumetric gas
    float currentStep = BASE_STEP_SIZE;
    float dither = hash(rayDir * 100.0 + vec3(time)) * currentStep;
    rayPos += rayDir * dither;
    
    // Accumulate glowing photon sphere energy
    float photonSphereGlow = 0.0;
    
    for(int i = 0; i < MAX_STEPS; i++) {
        float r2 = dot(rayPos, rayPos);
        float r = sqrt(r2);
        
        // Break if ray falls into the event horizon or escapes far away
        if (r < horizon || r > 45.0 || transmittance < 0.01) break;
        
        // ADAPTIVE STEPPING: Take bigger steps far away, tiny steps near the black hole
        currentStep = BASE_STEP_SIZE * clamp(r * 0.25, 0.5, 5.0);
        
        // KERR METRIC PHYSICS (Gravity + Frame Dragging)
        vec3 gravity = -normalize(rayPos) * (mass / r2);
        vec3 spinAxis = vec3(0.0, 1.0, 0.0);
        vec3 frameDrag = cross(spinAxis, normalize(rayPos)) * (spin * mass / (r2 * r));
        
        // Bend the ray
        rayDir = normalize(rayDir + (gravity + frameDrag) * currentStep);
        
        // Photon sphere logic (light trapped in orbit)
        if (r > 1.4 * mass && r < 1.6 * mass) {
            photonSphereGlow += 0.02 * currentStep;
        }
        
        float density = diskDensity(rayPos, horizon);
        if (density > 0.0) {
            float r_xz = length(rayPos.xz);
            vec3 tangent = normalize(vec3(-rayPos.z, 0.0, rayPos.x));
            
            // Gas moves faster closer to the hole
            float vel = sqrt(mass / r_xz) * 0.9; 
            float doppler = 1.0 + dot(rayDir, tangent) * vel * 2.5;
            
            float tempNorm = clamp(1.0 - (r_xz - horizon) / (8.0 * mass), 0.0, 1.0);
            tempNorm = pow(tempNorm, 1.8); 
            
            float apparentTemp = clamp(tempNorm * doppler, 0.0, 1.0);
            
            vec3 emitColor = temperatureToColor(apparentTemp) * density * 8.0;
            
            // Relativistic Beaming
            emitColor *= pow(max(doppler, 0.1), 4.0);
            
            // Beer-Lambert Law for accurate volumetric self-shadowing
            float absorption = exp(-density * currentStep * 4.5);
            
            color += emitColor * transmittance * currentStep;
            transmittance *= absorption;
        }
        
        // Polar Jets
        if (hasJets > 0.5) {
            float r_xz = length(rayPos.xz);
            float h = abs(rayPos.y);
            if (h > horizon && r_xz < h * 0.2) {
                float jetDensity = smoothstep(h * 0.2, 0.0, r_xz) * (1.0 / (h * 0.5));
                float pulse = 0.5 + 0.5 * sin(time * 8.0 - h * 3.0);
                vec3 jetColor = vec3(0.3, 0.6, 1.0) * jetDensity * pulse * 4.0;
                
                float absorption = exp(-jetDensity * currentStep * 1.5);
                color += jetColor * transmittance * currentStep;
                transmittance *= absorption;
            }
        }
        
        rayPos += rayDir * currentStep;
    }
    
    // Add escaping light from the photon ring
    color += vec3(1.0, 0.7, 0.4) * photonSphereGlow * transmittance;
    
    // Background Lensing
    float final_r = length(rayPos);
    if (final_r > 44.9 && showStars > 0.5) {
        vec2 skyUV = dirToEquirect(normalize(rayDir));
        vec3 skyColor = texture(skybox, skyUV).rgb * 1.5; // Boost background
        color += skyColor * transmittance;
    }
    
    // Post-Processing: ACES Tonemapping
    color = ACESFilm(color);
    
    // Post-Processing: Cinematic Camera Vignette
    float dist = length(uv);
    color *= smoothstep(0.8, 0.35, dist);
    
    // Final Gamma
    color = pow(color, vec3(1.0 / 2.2));
    fragColor = vec4(color, 1.0);
}
"""

# --- Procedural 360 (equirectangular) Universe Skybox ---
def generate_skybox(width=2048, height=1024, seed=42,
                     num_stars=8000, num_galaxies=260, num_bright_stars=45):
    rng = np.random.default_rng(seed)

    haze = rng.random((height, width)).astype(np.float32) * 0.015
    img = np.stack([haze * 0.9, haze * 0.95, haze * 1.15], axis=-1)

    def stamp(cx, cy, rx, ry, angle, color, amp):
        pad = int(max(rx, ry) * 4) + 2
        x0, x1 = int(cx - pad), int(cx + pad)
        y0, y1 = max(0, int(cy - pad)), min(height, int(cy + pad))
        if y0 >= y1 or x1 <= x0:
            return
        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)
        xx, yy = np.meshgrid(xs, ys)
        dx, dy = xx - cx, yy - cy
        ca, sa = np.cos(angle), np.sin(angle)
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        d2 = (u / rx) ** 2 + (v / ry) ** 2
        glow = np.exp(-d2 * 0.5) * amp
        xw = xx % width
        img[yy, xw, 0] += glow * color[0]
        img[yy, xw, 1] += glow * color[1]
        img[yy, xw, 2] += glow * color[2]

    galaxy_colors = [
        (0.90, 0.55, 0.25), (0.85, 0.40, 0.20), (0.90, 0.75, 0.50),
        (0.55, 0.65, 0.90), (0.95, 0.90, 0.80), (0.75, 0.55, 0.75),
    ]
    for _ in range(num_galaxies):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        rx = rng.uniform(2.5, 10.0)
        ry = rx * rng.uniform(0.35, 1.0) 
        angle = rng.uniform(0, np.pi)
        color = np.array(galaxy_colors[rng.integers(len(galaxy_colors))]) * rng.uniform(0.6, 1.0)
        amp = rng.uniform(0.18, 0.5)
        stamp(cx, cy, rx, ry, angle, color, amp)

    sx = rng.integers(0, width, num_stars)
    sy = rng.integers(0, height, num_stars)
    sb = rng.power(2.0, num_stars)
    st = rng.random(num_stars)
    for i in range(num_stars):
        x, y, b, t = sx[i], sy[i], sb[i], st[i]
        col = np.array([0.85 + 0.10 * t, 0.85 + 0.05 * t, 0.95 - 0.15 * t]) * b * 1.6
        img[y, x] += col
        if b > 0.6:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                xx_, yy_ = (x + dx) % width, min(max(y + dy, 0), height - 1)
                img[yy_, xx_] += col * 0.3

    bx = rng.uniform(0, width, num_bright_stars)
    by = rng.uniform(0, height, num_bright_stars)
    for i in range(num_bright_stars):
        cx, cy = bx[i], by[i]
        core_r = rng.uniform(1.6, 3.0)
        spike_len = rng.uniform(18, 55)
        color = (np.array([0.85, 0.9, 1.0]) if rng.random() > 0.3 else np.array([1.0, 0.85, 0.6]))
        stamp(cx, cy, core_r * 2.2, core_r * 2.2, 0.0, color, 1.4)   
        stamp(cx, cy, core_r, core_r, 0.0, color, 2.2)               
        stamp(cx, cy, spike_len, 0.6, 0.0, color, 0.9)                
        stamp(cx, cy, spike_len, 0.6, np.pi / 2, color, 0.9)          
        stamp(cx, cy, spike_len * 0.55, 0.4, np.pi / 4, color, 0.5)   
        stamp(cx, cy, spike_len * 0.55, 0.4, -np.pi / 4, color, 0.5)  

    img = np.clip(img, 0.0, 1.0)
    img = np.power(img, 1.0 / 1.9)
    return (img * 255).astype(np.uint8)

skybox_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skybox_360.png")
if not os.path.exists(skybox_path):
    print("Generating procedural 360 universe skybox (one-time)...")
    Image.fromarray(generate_skybox(), mode="RGB").save(skybox_path)

skybox_img = Image.open(skybox_path).convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
skybox_texture = ctx.texture(skybox_img.size, 3, skybox_img.tobytes())
skybox_texture.build_mipmaps()
skybox_texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
skybox_texture.repeat_x = True   
skybox_texture.repeat_y = False  

# --- Build Screen Geometry ---
quad = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4'))
program = ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
vao = ctx.simple_vertex_array(program, quad, 'in_vert')

program['resolution'].value = (WIDTH, HEIGHT)
program['skybox'].value = 0  

def update_camera():
    global cam_radius, cam_theta, cam_phi
    cam_theta = max(-np.pi/2 + 0.01, min(np.pi/2 - 0.01, cam_theta))
    
    x = cam_radius * np.cos(cam_theta) * np.sin(cam_phi)
    y = cam_radius * np.sin(cam_theta)
    z = cam_radius * np.cos(cam_theta) * np.cos(cam_phi)
    
    program['camPos'].value = (x, y, z)
    program['camTarget'].value = (0.0, 0.0, 0.0)

# --- Main Render Loop ---
clock = pygame.time.Clock()
start_time = time.time()
is_dragging = False
last_mouse_pos = (0, 0)

print("\n=== CONTROLS ===")
print("Left Click + Drag : Rotate Camera")
print("Mouse Wheel       : Zoom In / Out")
print("Up / Down Arrows  : Increase / Decrease Mass")
print("Right / Left      : Increase / Decrease Spin (Kerr Metric)")
print("'J' Key           : Toggle Relativistic Jets")
print("'S' Key           : Toggle Background Stars")
print("'F' Key           : Toggle Fullscreen\n")

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
        elif event.type == pygame.VIDEORESIZE:
            if not is_fullscreen:
                WIDTH, HEIGHT = event.w, event.h
                ctx.viewport = (0, 0, WIDTH, HEIGHT)
                program['resolution'].value = (WIDTH, HEIGHT)

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1: 
                is_dragging = True
                last_mouse_pos = event.pos
            elif event.button == 4: 
                cam_radius = max(6.0, cam_radius - 1.0)
            elif event.button == 5: 
                cam_radius = min(35.0, cam_radius + 1.0)
                
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                is_dragging = False
                
        elif event.type == pygame.MOUSEMOTION:
            if is_dragging:
                dx = event.pos[0] - last_mouse_pos[0]
                dy = event.pos[1] - last_mouse_pos[1]
                cam_phi -= dx * 0.005
                cam_theta += dy * 0.005
                last_mouse_pos = event.pos
                
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                black_hole_mass = min(4.0, black_hole_mass + 0.1)
            elif event.key == pygame.K_DOWN:
                black_hole_mass = max(0.2, black_hole_mass - 0.1)
            elif event.key == pygame.K_RIGHT:
                black_hole_spin = min(0.99, black_hole_spin + 0.05)
                print(f"Spin: {black_hole_spin:.2f}")
            elif event.key == pygame.K_LEFT:
                black_hole_spin = max(0.0, black_hole_spin - 0.05)
                print(f"Spin: {black_hole_spin:.2f}")
            elif event.key == pygame.K_j:
                jets_active = 0.0 if jets_active == 1.0 else 1.0
            elif event.key == pygame.K_s:
                stars_active = 0.0 if stars_active == 1.0 else 1.0
            elif event.key == pygame.K_f:
                is_fullscreen = not is_fullscreen
                pygame.display.toggle_fullscreen()
                info = pygame.display.Info()
                WIDTH, HEIGHT = info.current_w, info.current_h
                ctx.viewport = (0, 0, WIDTH, HEIGHT)
                program['resolution'].value = (WIDTH, HEIGHT)

    # Update Uniforms
    update_camera()
    program['time'].value = time.time() - start_time
    program['mass'].value = black_hole_mass
    program['spin'].value = black_hole_spin
    program['hasJets'].value = jets_active
    program['showStars'].value = stars_active

    # Render Frame
    ctx.clear()
    skybox_texture.use(location=0)
    vao.render(moderngl.TRIANGLE_STRIP)
    pygame.display.flip()
    
    clock.tick(60) 

pygame.quit()
sys.exit()
