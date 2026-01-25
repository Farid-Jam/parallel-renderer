#include "my_renderer/camera.h"
#include "my_renderer/linalg.h"
#include "my_renderer/transformations.h"

my_renderer::Camera::Camera(Vec3 position) : pos(position) {
    updateCameraVectors();
}

void my_renderer::Camera::updateCameraVectors() {
    my_renderer::Vec3 direction;
    direction.x = cosf(my_renderer::toRadians(yaw)) * cosf(my_renderer::toRadians(pitch));
    direction.y = sinf(my_renderer::toRadians(pitch));
    direction.z = sinf(my_renderer::toRadians(yaw)) * cosf(my_renderer::toRadians(pitch));
    
    front = normalize(direction);
    right = normalize(cross(front, {0.0f, 1.0f, 0.0f}));
    up = normalize(cross(right, front));
}

my_renderer::Mat4 my_renderer::Camera::getViewMatrix() const {
    return my_renderer::lookAt(pos, pos + front, up);
}