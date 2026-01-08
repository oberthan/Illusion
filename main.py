import math
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.widgets import Slider

# ---------------- CONFIG ----------------
model_path = "C:/Users/jonat/Documents/Jonathan_mindre.stl"
# ----------------------------------------


def load_mesh(model_path):
    mesh = trimesh.load(model_path, force="mesh")
    if mesh.is_empty:
        raise ValueError("Mesh is empty")
    return mesh


def compute_camera_position(angle, distance, eyeHeight):
    return np.array([
        math.sin(math.radians(angle)) * distance,
        math.cos(math.radians(angle)) * distance,
        eyeHeight
    ])


def filter_visible_faces(mesh, camPosition):
    vertices = mesh.vertices
    faces = mesh.faces
    normals = mesh.face_normals

    visible_faces = []
    visible_normals = []

    for i, face in enumerate(faces):
        face_vertices = vertices[face]
        face_center = face_vertices.mean(axis=0)
        view_vector = face_center - camPosition

        if np.dot(normals[i], view_vector) < 0:
            visible_faces.append(face)
            visible_normals.append(normals[i])

    return np.array(visible_faces), np.array(visible_normals)


def extract_used_vertices(vertices, faces, normals):
    unique_indices = np.unique(faces.flatten())
    index_map = {old: new for new, old in enumerate(unique_indices)}

    new_vertices = vertices[unique_indices]
    new_faces = np.array([[index_map[i] for i in face] for face in faces])

    return new_vertices, new_faces, normals


def project_model_to_ground_plane(vertices, camPosition):
    projected = []
    for v in vertices:
        rel = v - camPosition
        if rel[2] == 0:
            continue
        t = -camPosition[2] / rel[2]
        p = camPosition + t * rel
        projected.append(p)
    return np.array(projected)


def sort_faces_by_distance(vertices, faces, camPosition):
    face_centers = vertices[faces].mean(axis=1)
    distances = np.linalg.norm(face_centers - camPosition, axis=1)
    sorted_indices = np.argsort(distances)[::-1]  # farthest first
    return faces[sorted_indices], sorted_indices


def draw_filled_projected_mesh(ax, projected_vertices, faces, face_normals):
    ax.clear()
    polygons = [projected_vertices[face][:, :2] for face in faces]

    # Lambert shading
    light_dir = np.array([0, 0, 1])
    brightness = np.clip(face_normals @ light_dir, -1, 1)
    colors = plt.cm.gray(brightness / 2 + 0.35)

    collection = PolyCollection(
        polygons,
        facecolor=colors,
        edgecolor="black",
        linewidth=0
    )

    ax.add_collection(collection)
    ax.axis("equal")
    ax.set_xlim(projected_vertices[:, 0].min() - 10, projected_vertices[:, 0].max() + 10)
    ax.set_ylim(projected_vertices[:, 1].min() - 10, projected_vertices[:, 1].max() + 10)
    ax.set_title("Interactive Filled Projected Mesh")
    plt.draw()


# ---------------- MAIN ----------------
if __name__ == "__main__":
    # Load mesh once
    mesh = load_mesh(model_path)

    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.1, bottom=0.25)  # space for sliders


    # Initial parameters
    init_angle = 135
    init_distance = 300
    init_height = 170

    # Draw initial mesh
    def render(angle, distance, height):
        camPos = compute_camera_position(angle, distance, height)
        visible_faces, visible_normals = filter_visible_faces(mesh, camPos)
        vertices, faces, normals = extract_used_vertices(mesh.vertices, visible_faces, visible_normals)
        faces, sorted_idx = sort_faces_by_distance(vertices, faces, camPos)
        normals = normals[sorted_idx]
        projected = project_model_to_ground_plane(vertices, camPos)
        draw_filled_projected_mesh(ax, projected, faces, normals)

    render(init_angle, init_distance, init_height)

    # ---------------- Sliders ----------------
    ax_angle = plt.axes([0.1, 0.15, 0.8, 0.03])
    slider_angle = Slider(ax_angle, "Angle", 0, 360, valinit=init_angle)

    ax_distance = plt.axes([0.1, 0.1, 0.8, 0.03])
    slider_distance = Slider(ax_distance, "Distance", 50, 600, valinit=init_distance)

    ax_height = plt.axes([0.1, 0.05, 0.8, 0.03])
    slider_height = Slider(ax_height, "Height", 50, 500, valinit=init_height)

    # Update function for sliders
    def update(val):
        render(slider_angle.val, slider_distance.val, slider_height.val)

    slider_angle.on_changed(update)
    slider_distance.on_changed(update)
    slider_height.on_changed(update)

    plt.show()
