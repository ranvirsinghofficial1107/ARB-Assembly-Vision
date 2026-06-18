from roboflow import Roboflow

rf = Roboflow(api_key="h4NaN2cmsgWZgk3ZxDLD")
project = rf.workspace().project("gearshift-assembly")

print("Project Info:")
print(f"Name: {project.name}")
print(f"Type: {project.type}")
print(f"Classes on Roboflow:")
print(project.classes)
