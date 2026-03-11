# **Multi-Threaded CPU Rendering Engine**
<p align="center">
  <img src="images/demo.gif" width="800">
</p>

**[▶ Run in browser]([https://software-renderer-demo.netlify.app/](https://imgur.com/gallery/software-renderer-demo-3PtyNzQ))**

A high-performance, zero dependency 3D graphics pipeline built from scratch in C++. This project simulates the functionality of a hardware GPU (Vertex Shader → Rasterizer → Fragment Shader) entirely in software, leveraging multi-core parallelism, SIMD, and cache-aware architecture to achieve real-time framerates without graphics API like OpenGL.

## **The Pipeline**
```mermaid
flowchart TD
    subgraph Geometry_Stage [Geometry & Lighting]
        direction LR
        A[<b>Raw Vertices</b>] -->|Model Matrix| B(<b>World Pos</b>)
        B -->|View Matrix| C(<b>View Space</b>)
        C -->|Face Normal| L[<b>Lighting Calc</b><br/>Flat Shading]
    end

    subgraph Rasterization_Stage [Coordinate Transformation]
        direction LR
        C -->|Projection| D(<b>Clip Space</b>)
        D -->|Perspective Divide| E(<b>NDC</b>)
        E -->|Viewport| F[<b>Screen Space</b>]
    end

    subgraph Fragment_Stage [Rasterization & Output]
        direction LR
        F --> G{<b>Tile Binning</b>}
        G --> H[<b>Barycentric</b>]
        H --> J{<b>Depth Test</b>}
        J -->|Pass| K[<b>Pixel Buffer</b>]
    end

    L --> K
    F --> G

    style Geometry_Stage fill:#e1f5fe,stroke:#01579b,stroke-width:2px,color:black
    style Rasterization_Stage fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:black
    style Fragment_Stage fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,color:black
```
### **Geometry & Lighting**
The geometry stage handles the transformation of raw mesh data into viewable 3D coordinates:
* **Mesh Loading**: Raw vertices are pasred from `.OBJ` files using the OBJLoader.
* **World Transform**: Vertices are multiplied by a **Model Matrix**, applying translation, rotation, and scaling to place the object into the scene.
* **View Transform**: The engine multiplies World Space vertices by the **View Matrix** (The inverse of the camera's transform) to align the world to the user's perspective.
* **Lighting Calculation**: For **Flat shading**, face normals are computed per triangle. The brightness is determined by the dot product between the face normal and the light direction.

### **Coordinate Transformation**
This stage creates the 3D perspective effect and maps geometry to the 2D screen:
* **Projection**: Vertices are multipled by a custom **Projection Matrix**, transforming them from View Space to **Clip Space**. This defines the camera frustum and handles the field of view (FOV).
* **Perspective Divide**: The engines divides the vector's xyz componenets by its homogenous w component. This nonlinear operation creates perspective foreshortening and results in **Normalized Device Coordinates (NDC)**.
* **Viewport Transform**: The NDC values (ranging from -1 to 1) are remapped to **Screen Space** pixel coordinates, finalizing the position for every vertex on the monitor.

### **Rasterization & Output**
This stage handles the high-performance conversion of geometry into image data:
* **Tile-Based Multi-Threading** The screen is divided into non-overlapping tiles, which are processed concurrently by worker threads. This approach optimizes **CPU Cache Locality **(L1/L2) and eliminates the need for mutex locks on the frame buffer.
* **Barycentric Rasterization**: The engine uses edge functions and barycentric math to determine pixel coverage and interpolate attributes across the triangle surface.
* ** Depth Testing (Z-Buffering)**: To solve the visibility problem, every pixel checks its depth ($z$-value) against a global Z-Buffer. Only the closest fragments are drawn, ensuring solid objects correctly block those behind them.
* **Pixel Output**: The final calculated color, derived from the flat shading model, is written to the linear pixel array (SDL Surface), which is then blitted to the window.

## **Build Instructions**
This project uses **CMake** for build configuration and requires a C++17 compliant compiler. The only external requirement is **SDL2** for creating the window and displaying the final pixel buffer.

### **Prerequisites**
* **C++ Compiler** (GCC, Clang, or MSVC) supporting C++17
* **CMake** (Version 3.10+)
* **SDL2 Development Libraries**
    * *Ubuntu/Debian:* `sudo apt-get install libsdl2-dev`
    * *macOS (Homebrew):* `brew install sdl2`
    * *Windows:* Install via Vcpkg or standard installer

### **Compiling & Running**
```bash
# Clone the repository
git clone [https://github.com/farid-jam/Software-Renderer.git](https://github.com/farid-jam/Software-Renderer.git)
cd Software-Renderer

# Create build directory
mkdir build && cd build

# Configure and Build
cmake ..
make

# Run the engine
./Rasterizer
```
