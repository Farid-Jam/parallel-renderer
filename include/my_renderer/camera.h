#pragma once

#include "my_renderer/linalg.h"

namespace my_renderer {
    class Camera {
        public:
            float aspectRatio = 16.0f/9.0f;
            float fov = 90.0f;
            float nearPlane = 0.01f;
            float farPlane = 50.0f;

            Vec3 pos = {0.0f, 0.0f, 0.0f};
            Vec3 front = {0.0f, 0.0f, -1.0f};
            Vec3 up = {0.0f, 1.0f, 0.0f};
            Vec3 right = {1.0f, 0.0f, 0.0f};

            float pitch = 0.0f;
            float yaw = -90.0f;
            float speed = 5.0f;
            float sensitivity = 1.0f;

            Camera(Vec3 position = {0.0f, 0.0f, 0.0f});
            void updateCameraVectors();
            Mat4 getViewMatrix() const;
    };
}