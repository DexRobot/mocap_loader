from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hand-trajectory-loader",
    version="0.1.0",
    author="Dexrobot Team",
    description="PyTorch Dataset loader for human hand motion capture trajectories",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="http://192.168.10.116/ai/hand_trajectory_loader",
    project_urls={
        "Source": "git@192.168.10.116:ai/hand_trajectory_loader.git",
        "Issue Tracker": "http://192.168.10.116/ai/hand_trajectory_loader/-/issues",
    },
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "torch>=1.10.0",
        "numpy>=1.19.0,<1.24",
        "scipy>=1.7.0",
        "pylance>=0.9.0",
        "pyarrow>=10.0.0",
        "tqdm",
        "huggingface_hub>=0.19.0",
        "open3d>=0.16.0",
        "trimesh>=3.20.0",
        "pytest>=6.0",
        "chumpy",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "isort",
            "flake8",
        ],
        "examples": [
            "tqdm",
            "matplotlib",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)