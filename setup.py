from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'voice_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'models', 'piper'),
         glob('models/piper/*')),
    ],
    package_data={'voice_control': ['tools.json']},
    include_package_data=True,
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='me',
    maintainer_email='me@me.com',
    description='ROS 2 voice commands using Silero VAD, Whistle and Needle',
    license='TODO' ,
    entry_points={
        'console_scripts': [
            'voice_control = voice_control.voice_control_node:main',
        ],
    },
)
