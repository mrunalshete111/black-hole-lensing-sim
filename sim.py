import pygame
import moderngl
import numpy as np
import sys
import time

# --- Setup Window and GPU Context ---
pygame.init()
WIDTH, HEIGHT = 1000, 800
pygame.display.set_mode((WIDTH, HEIGHT), pygame.OPENGL | pygame.DOUBLEBUF)
pygame.display.set_caption("Ultimate 3D Relativistic Black Hole")
ctx = moderngl.create_context()

# --- Physics & Camera State ---
cam_radius = 12.0
cam_theta = 0.2  # Elevation angle
cam_phi = 0.0    # Azimuth angle
black_hole_mass = 1.0
jets_active = 1.0  # 1.0 is on, 0.0 is off
stars_active = 1.0 # 1.0 is on, 0.0 is off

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
uniform float hasJets;
uniform float showStars;

#define MAX_STEPS 200
#define STEP_SIZE 0.15

// Noise function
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

float diskDensity(vec3 p) {
    float r = length(p.xz);
    if (r < 3.0 * mass || r > 10.0 * mass) return 0.0;
    float h = abs(p.y);
    if (h > 0.4) return 0.0;
    float angle = atan(p.z, p.x) - time * 1.5 * sqrt(mass / (r*r*r));
    vec3 rotP = vec3(r * cos(angle), p.y, r * sin(angle));
    float n = noise(rotP * 3.0);
    return smoothstep(0.4, 0.0, h) * smoothstep(10.0 * mass, 7.0 * mass, r) * smoothstep(3.0 * mass, 4.0 * mass, r) * n;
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
    
    for(int i = 0; i < MAX_STEPS; i++) {
        float r2 = dot(rayPos, rayPos);
        float r = sqrt(r2);
        if (r < 2.0 * mass || r > 25.0) break;
        
        vec3 gravity = -normalize(rayPos) * (mass / r2);
        rayDir = normalize(rayDir + gravity * STEP_SIZE);
        
        float density = diskDensity(rayPos);
        if (density > 0.0) {
            vec3 tangent = normalize(vec3(-rayPos.z, 0.0, rayPos.x));
            float doppler = 1.0 + dot(rayDir, tangent) * 1.8;
            vec3 emitColor = vec3(1.0, 0.5, 0.15) * density * 2.5;
            emitColor *= pow(max(doppler, 0.1), 3.0);
            color += emitColor * transmittance * STEP_SIZE;
            transmittance *= (1.0 - density * STEP_SIZE);
        }
        
        if (hasJets > 0.5) {
            float r_xz = length(rayPos.xz);
            float h = abs(rayPos.y);
            if (h > 2.0 * mass && r_xz < h * 0.25) {
                float jetDensity = smoothstep(h * 0.25, 0.0, r_xz) * (1.0 / (h * 0.5));
                float pulse = 0.5 + 0.5 * sin(time * 5.0 - h * 2.0);
                vec3 jetColor = vec3(0.2, 0.6, 1.0) * jetDensity * pulse * 3.0;
                color += jetColor * transmittance * STEP_SIZE;
                transmittance *= (1.0 - jetDensity * STEP_SIZE * 0.5);
            }
        }
        rayPos += rayDir * STEP_SIZE;
    }
    
    float final_r = length(rayPos);
    if (final_r > 24.9 && showStars > 0.5) {
        vec3 p = normalize(rayDir) * 300.0;
        float starVal = fract(sin(dot(p, vec3(12.9898, 78.233, 45.164))) * 43758.5453);
        float starPower = pow(starVal, 150.0) * 2.5;
        vec3 starColor = mix(vec3(0.6, 0.8, 1.0), vec3(1.0, 0.9, 0.7), fract(starVal * 10.0));
        color += starColor * starPower * transmittance;
    }
    
    color = color / (1.0 + color);
    color = pow(color, vec3(1.0 / 2.2));
    fragColor = vec4(color, 1.0);
}
"""

# --- Build Screen Geometry ---
quad = ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4'))
program = ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
vao = ctx.simple_vertex_array(program, quad, 'in_vert')

program['resolution'].value = (WIDTH, HEIGHT)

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
print("'J' Key           : Toggle Relativistic Jets")
print("'S' Key           : Toggle Background Stars\n")

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1: 
                is_dragging = True
                last_mouse_pos = event.pos
            elif event.button == 4: # Scroll Up
                cam_radius = max(6.0, cam_radius - 1.0)
            elif event.button == 5: # Scroll Down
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
                black_hole_mass = min(3.0, black_hole_mass + 0.1)
            elif event.key == pygame.K_DOWN:
                black_hole_mass = max(0.2, black_hole_mass - 0.1)
            elif event.key == pygame.K_j:
                jets_active = 0.0 if jets_active == 1.0 else 1.0
            elif event.key == pygame.K_s:
                stars_active = 0.0 if stars_active == 1.0 else 1.0

    # Update Uniforms
    update_camera()
    program['time'].value = time.time() - start_time
    program['mass'].value = black_hole_mass
    program['hasJets'].value = jets_active
    program['showStars'].value = stars_active

    # Render Frame
    ctx.clear()
    vao.render(moderngl.TRIANGLE_STRIP)
    pygame.display.flip()
    
    clock.tick(60) 

pygame.quit()
sys.exit()
