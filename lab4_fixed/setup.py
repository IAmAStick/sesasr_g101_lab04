from setuptools import find_packages, setup

package_name = 'lab04_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ivana',
    maintainer_email='ivana.djajic99@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    package_data={
        package_name: ['tag_positions.txt'],
    },
    entry_points={
        'console_scripts': [
            'ekf_node = lab04_pkg.ekf_node:main',
            'ekf_real_node = lab04_pkg.ekf_real_node:main',
        ],
    },
)
