# FenrirEyes

## Basic Event Visualization Demo

SSH onto FenrirEyes with X forwarding enabled

```
$ ssh -X ncs@FenrirEyes
$ cd Eben/FenrirEyes
```

There should exist a python virtual environment, activate with the following command:

```
ncs@FenrirEyes:~/Eben/FenrirEyes$ source ~/ebenvenv/bin/activate
```

Then to see events:

```
python scripts/dv_processing_example.py --calib_json FenrirEyes_calibration.json --hot_pixel_dir hot_pixels_FenrirEyes
```

Pass the flag `--no_filters` to see unfiltered events.

## Depth Perception Demo

From the project directory, simply run the executable:

```
ncs@FenrirEyes:~/Eben/FenrirEyes$ build/DepthDemo --calibration-json FenrirEyes_calibration.json --hot-pixels-dir hot_pixels_FenrirEyes --sbm-num-threads 12  --max-events-in-buffer 24000
```

`--sbm-num-threads` is one of many adjustable flags, in this case controlling the number of threads dispatched for each stereo block matching operation.

If the executable does not exist for some reason, rebuild it as follows.

Really nice settings for nearby depth estimation at 20Hz:

```
build/DepthDemo --calibration-json fenrir_calibration.json --hot-pixels-dir hot_pixels_fenrir --sbm-num-threads 12  --max-events-in-buffer 12000 --client-addr 172.16.222.30 --read-camera-ms 50 --sbm-search-start 100 --sbm-search-stop 200 --sbm-min-correlation 0.7 --sbm-event-downsampling 10
```

Nice settings on hugin:

```
build/DepthDemo --calibration-json mimir_jr_calibration.json --hot-pixels-dir hot_pixels_fenrir --sbm-num-threads 28  --read-camera-ms 50 --max-events-in-buffer 7000 --event-accumulator-ms 100
```

## Depth Perception Demo Rendered on Client

Rendering on FenrirEyes and sending the GUI over SSH creates unnecessary overhead. Run the client script from the directory of this repository

```
python scripts/FenrirEyes_depth_vis_client.py --calib_json FenrirEyes_calibration.json
```

The dependencies for the above script are `numpy`, `opencv-python`, and `zmq`. The calibration file is so that the depth color key can be calculated correctly. The script can write a video if desired:

```
python scripts/FenrirEyes_vis_client.py --calib_json FenrirEyes_calibration.json --record_video --video_name <DEFAULT=recording.mp4>
```

The video will be saved after you interrupt the application with `Ctrl+C`. Run the demo on the robot but now pointing it towards the local IP address of the client; if running from hugin:

```
ncs@FenrirEyes:~/Eben/FenrirEyes$ build/DepthDemo --calibration-json FenrirEyes_calibration.json --hot-pixels-dir hot_pixels_FenrirEyes --sbm-num-threads 12  --max-events-in-buffer 24000 --client-addr 172.16.222.30
```

#### Troubleshooting

Starting the demo on the robot before opening the client listener may cause depth frames to backlog on the robot, which will consume too much memory and look really weird when you run the visualization.

Trying to run the C++ visualization client on gnome, I found that you first have to tell GDK what platform it's on (run the following command before starting the visualization client):

```
export GDK_BACKEND=x11
```

Also, the visualization client may crash immediately if you run it from the vscode terminal.

### Build Instructions

Assuming `gcc` and `cmake` are installed and working and that dependencies from the next secion have been installed (which is likely unless the system was wiped),

Make sure the build directory exists and enter it

```
ncs@FenrirEyes:~/Eben/FenrirEyes$ mkdir build
ncs@FenrirEyes:~/Eben/FenrirEyes$ cd build
```

Configure cmake to build an optimized executable and run the compilation:

```
ncs@FenrirEyes:~/Eben/FenrirEyes/build$ cmake -DCMAKE_BUILD_TYPE=Release ..
ncs@FenrirEyes:~/Eben/FenrirEyes/build$ make -j8
```

Now the executable `DepthDemo` should be present in the `build` directory.

#### Troubleshooting

On another system, I got the bizarre error

```
/usr/bin/x86_64-linux-gnu-ld.bfd: /usr/lib/x86_64-linux-gnu/libfmt.so.10.1.0: undefined reference to `__cxa_call_terminate@CXXABI_1.3.15'
```

Deepseek suggested that cmake needs to be explicitly pointed towards the right linker flags, and this fixed the issue:

```
cmake -DCMAKE_EXE_LINKER_FLAGS="-L/usr/lib/gcc/x86_64-linux-gnu/15" -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/lib/gcc/x86_64-linux-gnu/15" DCMAKE_BUILD_TYPE=Release ..
```

### Dependencies

The following should already be installed on the system, but if something breaks, re-installation may be necessary.

1) [cnpy](https://github.com/rogersce/cnpy)

2) libfmt (Might be installable by `apt` or may need to build from source)

3) OpenCV (`sudo apt install libopencv-dev libopencv-viz-dev`)

4) [dv-processing](https://dv-processing.inivation.com/master/installation.html)

5) Boost (`sudo apt install libboost-all-dev`)

6) ZeroMQ (`sudo apt install libzmq3-dev cppzmq-dev`)

7) Eigen (`sudo apt install libeigen3-dev`)