from roboflow import Roboflow

API_KEY = "h4NaN2cmsgWZgk3ZxDLD"
rf = Roboflow(api_key=API_KEY)
project = rf.workspace().project("gearshift-assembly")

print(f"Project Name: {project.name}")
print(f"Total Images: {project.images}")

print("\nAvailable Versions:")
versions = project.versions()
if not versions:
    print("No generated versions found. You might need to click 'Generate' on the Roboflow website first.")
else:
    for v in versions:
        print(f" - Version {v.version}: {v.name} ({v.images} images)")
