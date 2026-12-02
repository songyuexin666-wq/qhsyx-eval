from setuptools import setup, find_packages

package_name = 'graph_scorer'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'setuptools',
        'torch',
        'numpy',
        'scipy',
        'pyyaml',
        'jsonschema>=4.18',
    ],
    zip_safe=True,
    maintainer='developer',
    maintainer_email='dev@example.com',
    description='Observed graph interface for C3 multi-robot DreamerV3',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
