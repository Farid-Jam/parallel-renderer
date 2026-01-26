# Multi-Threaded CPU Rendering Engine
![Statue of Greek muse Erato](images/erato-statue.png)
A high-performance, zero dependency 3D graphic's pipeline built from scratch in C++. This project simulates the functionality of a hardware GPU (Vertex Shader &rarr Rasterizer &rarr Fragment Shader) entirely in software, leveraging multi-core parallelism, SIMD, and cache-aware architecture to achieve real-time framerates without graphics API like OpenGL.

## The Pipeline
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

    %% Connect the rows
    L --> K
    F --> G

    % 'color' = #00000000

    style Geometry_Stage fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    style Rasterization_Stage fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style Fragment_Stage fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
```
