![badge](https://img.shields.io/badge/python-3.13-orange.svg)
![badge](https://img.shields.io/badge/Panda3D-1.10.16-green.svg)
![badge](https://img.shields.io/badge/Cython-3.2.3-green.svg)
![badge](https://img.shields.io/badge/numpy-2.2.6-green.svg)
![badge](https://img.shields.io/badge/scipy-1.16.2-green.svg)
![badge](https://img.shields.io/badge/shapely-2.1.2-green.svg)
![badge](https://img.shields.io/badge/cv2-4.11-green.svg)

# sea-archipelago

This repository is the second installment in the archipelago series.
The first installment, [sky-archipelago](https://github.com/taKana671/sky-archipelago) featured islands floating in a sea of clouds, but this time, the islands float on the ocean. The theme is to create almost everything procedurally.


https://github.com/user-attachments/assets/aae30948-8f8b-4e31-966e-ef98092b633e

<br>

The ocean is rendered by animating the vertices of a transparent, flat 3D plane using a shader to simulate waves.
Colors are drawn in concentric circles on the plane, and the colors at the edges of the circles are blurred.
<br>

The terrain is based on dynamically generated Voronoi noise.
I excluded Voronoi cells with clipped edges and created a heightmap image by applying a gradient to the peripheries of the remaining cells.
Then, I overlaid a different noise pattern within the cells.
I performed a further Voronoi subdivision on the remaining cells, dynamically generated 3D models from the vertices of each cell, and stacked these 3D models like building blocks to construct houses.
I subtracted the areas occupied by the houses from the original cells, used functions like `cv2.connectedComponentsWithStats` and `cv2.distanceTransform` to identify locations for planting trees within the remaining areas, and placed tree models there.


<img width="1138" height="698" alt="maps" src="https://github.com/user-attachments/assets/3f297fe5-28f9-4b6e-8f8f-73065b851612" />


# Requirements

* Panda3D 1.10.16
* Cython 3.2.3
* numpy 2.2.6
* scipy 1.16.2
* shapely 2.1.2
* matplotlib 3.10.7
* opencv-contrib-python 4.11.0.86
* opencv-python 4.11.0.86
* PyYAML 6.0.3

# Environment

* Python 3.13
* Windows11

# Usage

### Clone this repository.

```
git clone --recursive https://github.com/taKana671/sea-archipelago.git sea_archipelago
```

### Build cython code.

If you do not build the Cython code, Python code will be used to generate noise. <br>
Python code takes longer to generate noise than Cython code.

```
cd sky_archipelago
python setup.py build_ext --inplace
```

If the error like "ModuleNotFoundError: No module named ‘distutils’" occurs, install the setuptools.

```
pip install setuptools
```

### Run sea_archipelago.py

```
python sea_archipelago.py
```

* By changing the settings in ```sea_archipelago_config.yaml```, you can switch modes as shown below.

<table>
    <tr>
      <th>key</th>
      <th>value</th>
      <th>description</th>
    </tr>
    <tr>
      <th>mode</th>
      <th>1</th>
      <th align="left">Fixed camera position</th>
    </tr>
    <tr>
      <th></th>
      <th>2</th>
      <th align="left">You can change the camera's position and orientation using the keyboard.</th>
    </tr>
    <tr>
      <th></th>
      <th>3</th>
      <th align="left">You can rotate the islands by dragging with the mouse.</th>
    </tr>
    <tr>
      <th>do_positioning</th>
      <th>true</th>
      <th align="left">Setting to true allows you to position camera using keyboard. (The mode in sea_archipelago_config.yaml must be either 1 or 3.) Since it was difficult to adjust the camera positions, this feature was created to facilitate positioning. For details, please refer to the code in sea_archipelago.py.</th>
    </tr>
</table>

* When the ```mode``` in ```sea_archipelago_config.yaml``` is set to 2, the keyboard shortcuts are as follows.

<table>
    <tr>
      <th>key</th>
      <th>description</th>
    </tr>
    <tr align="left">
      <th>up arrow</th>
      <th>Move forward.</th>
    </tr>
    <tr align="left">
      <th>left arrow</th>
      <th>Turn left.</th>
    </tr>
    <tr align="left">
      <th>right arrow</th>
      <th>Turn right.</th>
    </tr>
    <tr align="left">
      <th>down arrow</th>
      <th>Move backward.</th>
    </tr>
    <tr align="left">
      <th>u</th>
      <th>Go up.</th>
    </tr>
    <tr align="left">
      <th>d</th>
      <th>Go down.</th>
    </tr>
</table>

* Other keyboard shortcuts are as follows.

<table>
    <tr>
      <th>key</th>
      <th>description</th>
    </tr>
    <tr>
      <th>Esc</th>
      <th align="left">Close the screen.</th>
    </tr>
    <tr>
      <th>t</th>
      <th align="left">Toggles physical object display on and off.</th>
    </tr>
    <tr>
      <th>w</th>
      <th align="left">Toggles wireframe display on and off.</th>
    </tr>
</table>

