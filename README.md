# Multi-Threaded CPU Rendering Engine
![Statue of Greek muse Erato](images/erato-statue.png)
A high-performance, zero dependency 3D graphic's pipeline built from scratch in C++. This project simulates the functionality of a hardware GPU (Vertex Shader &rarr Rasterizer &rarr Fragment Shader) entirely in software, leveraging multi-core parallelism, SIMD, and cache-aware architecture to achieve real-time framerates without graphics API like OpenGL.

## The Pipeline
```mermaid
flowchart TD
    subgraph Geometry_Stage [Geometry Stage]
        A[<b>Raw Vertices</b><br/>Local Space] -->|Model Matrix| B(<b>World Position</b><br/>Global Coords)
        B -->|View Matrix| C(<b>View Space</b><br/>Camera Coords)
        C -->|Projection Matrix| D(<b>Clip Space</b><br/>Homogeneous Coords)
        D -->|Perspective Divide| E(<b>NDC</b><br/>Normalized Device Coords)
    end

    subgraph Rasterization_Stage [Rasterization Stage]
        E -->|Viewport Transform| F[<b>Screen Space</b><br/>Pixel Coords]
        F --> G{<b>Tile Assignment</b><br/>Multi-threaded Binning}
        G --> H[<b>Barycentric Traversal</b><br/>Per-Tile Rasterization]
    end

    subgraph Fragment_Stage [Fragment & Shading Stage]
        H -->|Interpolate Attributes| I[<b>Fragment Data</b><br/>Normal, UV, WorldPos]
        I --> J{<b>Depth Test</b><br/>Z-Buffer Check}
        J -->|Pass| K[<b>Phong Lighting</b><br/>Ambient + Diffuse + Specular]
        K --> L[<b>Pixel Buffer</b><br/>Final Color]
    end

    style Geometry_Stage fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    style Rasterization_Stage fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style Fragment_Stage fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
```
