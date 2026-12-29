# KAME ver. 9 — User's Manual

*2026/9/15 — Kentaro Kitagawa*

# Preface

KAME is a multi-threaded measurement program written in C++ that supports automation via Ruby/Python scripts and can handle any measurement (as long as you write a driver for it).

It is used in our laboratory for ODMR/solid-state NMR physical property research, but it is not specifically for ODMR/NMR — it is general-purpose. If the instruments are supported, no programming changes are required. Graphs of scalar quantities (temperature, voltage, etc.) can be combined freely.

The license is the open-source GPL (GNU Public License) version 2 or later.

## Features

### General

Multi-threaded (uses Software Transactional Memory for synchronization)

Fast graph rendering with OpenGL

Any combination of scalar quantities (temperature, voltage, etc.) can be graphed

Save/restore of nearly all settings

Nearly full control via Python3/Ruby scripts

Communication errors are safely handled via exception catching

All data acquired from instruments is logged / can be re-analyzed later

Every session is journaled without being asked: what was set, who set it, and
when (see [Measurement Journal](#measurement-journal))

### NMR Section

NI DAQ devices can be used as pulser / oscilloscope

Real-time spectral analysis via FFT/MUSIC/MEM etc.

Relaxation curves (T1, T2, Tst.e.) also fitted in real-time

Fourier step-sum magnetic field/frequency sweep spectrum measurement

Window function (convolution) for relaxation/spectrum measurements can be changed even after measurement

## Required Libraries

The required libraries are listed below.

### Runtime

KAME is a Qt application, so Qt is required.

Python3 (can be used for measurement automation (optional). Uses pybind11 at build time.)

Jupyter (notebook/qtconsole) (when using IPython)

Ruby (object-oriented language. Used for measurement automation and saving/loading settings. Pre-installed on Mac.) http://www.ruby-lang.org/en/

GSL (GNU Scientific Library. Used for nonlinear fitting and interpolation.) http://www.gnu.org/software/gsl/

FFTW (ver. 3 series. FFT library.) http://www.fftw.org/

linux-gpib (Required when using GPIB on Linux.) http://linux-gpib.sourceforge.net/

National Instruments NI-488.2 driver (Required only when using NI GPIB drivers on Windows x86(-64).)

National Instruments DAQmx (Required only when using NI DAQ devices.) http://www.ni.com/dataacquisition/nidaqmx.htm

libtool-ltdl (Linux/Mac only. GNU libtool dynamic module loader. Required for loading modules at startup.)

libusb (Required for controlling USB devices.)

libdc1394 (Mac only. When using FireWire-connected cameras.)

Euresys eGrabber (When using grablink/coaxlink-connected cameras.)

zlib (For raw data compression)

# Installation

The KAME program and related files can be downloaded at: https://kitag.issp.u-tokyo.ac.jp/automated-measurement-program-kame/

## Installation on Mac OS X

#### Installing from Source Code

Tested on Tohoe/Sequoia/Ventura with Qt 6.10 + XCode + XCode command-line tools + MacPorts.

Install MacPorts, then pybind11, py3\*\*-pybind11, py3\*\*-numpy, fftw-3, gsl, libtool, zlib, libusb, eigen3, (libdc1394). The bundled .pro file for qmake assumes MacPorts is installed at the standard /opt/local. When building a universal binary, install all packages except fftw-3 with the +universal variant; install fftw-3 with +universal +clang13 -gfortran.

If multiple Python versions are installed, KAME will use the first Python for which pybind11 is found.

Install Qt 6.8 or later from the official open-source version (not MacPorts), and include the Qt 5 Compatibility Module during installation. Versions before Qt 6.8 have a bug where keyboard input is occasionally not accepted.

When using Thamway USB devices, copy fx2fw.bix, slow_dat.bin, and fullspec_dat.bin into the modules/nmr/thamway folder in the source code before building.

If needed, install the Euresys eGrabber. For Apple Silicon, the dext version is sufficient.

If needed, install Jupyter and other packages — for example from MacPorts: py3\*\*-notebook, (py3\*\*-qtconsole, py3\*\*-pyside/pyqt5), py3\*\*-matplotlib, py3\*\*-scipy. With Homebrew instead of MacPorts: brew install jupyter, etc. Open kame.pro in Qt Creator and build. If there are problems, add /opt/local/bin to the PATH in the project build configuration.

If you get an xcodebuild error during QMake, see: http://stackoverflow.com/questions/33728905/qt-creator-project-error-xcode-not-set-up-properly-you-may-need-to-confirm-t — If problems occur after an OS X upgrade, you may need to reinstall XCode. After installing XCode, launch XCode.app to accept the license and install additional frameworks. If command-line tools are not installed, run: xcode-select --install. You may also need to delete the old build directory. If still failing, try a newer version of Qt. If you have drivers using vendor kexts, change the security policy accordingly.

In Qt Creator's Project Run Settings, uncheck the “Add DYLD_LIBRARY_PATH to environment” checkbox. Without this, the application will not start. To use pdb etc., run in Terminal.

NI drivers are \*no longer required\* for NI USB-GPIB-HS(+) operation (v 8.0).

NI USB-B / USB-HS / USB-HS+ / KUSB-488A / MC USB-488 operate via the usermode driver in modules/charinterface/usermode-linux-gpib/ (a usermode port of the linux-gpib 4.3.6 kernel driver). No kernel module required. This is the only way to use USB-GPIB on Apple Silicon Macs. Supports NI USB-B, USB-HS, USB-HS+, KUSB-488A, and MC USB-488 adapters on macOS, Linux, and Windows without installing any kernel modules or proprietary drivers.

Compatibility headers (osx_compat.h / win_compat.h) replace Linux kernel APIs (kmalloc, spinlocks, USB URBs) with POSIX/libusb (or Win32) equivalents.

(Intel CPU) On Macs with NI488.2 installed, additional steps are required; otherwise KAME will crash when loading the charinterface module at startup. See: https://www.ni.com/support/documentation/bugs/22/ni-488-2-21-5-known-issues.html#

(Apple Silicon) Qt Creator 8 or later is recommended.

## Installation on Linux PC

(Note: Currently not supported.) Operation was verified on 32/64-bit x86 Fedora 14 and 15.

However, use of the National Instruments DAQmx driver has been verified only on 32-bit Fedora 14.

### Preparation

The following describes how to set up an environment where KAME can be both run and compiled.

#### Fedora Installation

Installation from DVD is recommended. Select “KDE Software Development Environment” etc. Having “Fedora Eclipse” is also convenient.

Separating /boot, /, and /home partitions while leaving free space makes it convenient to boot multiple Linux systems. For example, when installing another version of Fedora, you can use the free space as / while sharing /boot and /home with the original. Be sure to copy the contents of /boot/grub/grub.conf beforehand. Furthermore, it is better to put / and /home on LVM.

If keeping Windows, shrink the Windows partition beforehand, then install Fedora. At that time, you must install into the remaining space while keeping the Windows partitions (usually the first two) intact.

Run “Software Update” before the following steps.

Set up an environment where OpenGL works properly. (Up to Fedora 15) For nVidia GPUs, download and install the Linux driver from the nVidia website. In that case, you need to reinstall every time the kernel is updated.

##### Library Installation

If not installed, select the following packages from “Add/Remove Software”, or use yum install from the command line (as root).

gsl-devel, fftw-devel, atlas-sse2-devel, libgfortran, ruby, ruby-devel, kdelibs-devel, kernel-devel, libtool-ltdl-devel, rpmdevtools

The following packages are also useful.

ccache, redhat-rpm-config

For those who compile: to enable the rpmbuild command for regular users, run rpmdev-setuptree as a regular user from the command line. This will create RPM packages in the ~/rpmbuild folder.

##### Linux GPIB Driver Installation

On Linux, the National Instruments NI-488.2 driver is also available, but I have not verified this.

RPM and SRPM packages for Fedora are available on the same site as KAME.

For details, refer to the official documentation: http://linux-gpib.sourceforge.net/doc_html/index.html

###### Installation

###### Installing from Binary (Easy)

Install the linux-gpib and kmod-linux-gpib RPMs. From the command line, use rpm -ivh etc. as root. For upgrades, use rpm -Uvh.

kmod-linux-gpib must match the kernel version (check with uname -r). Do not carelessly update the kernel.

###### Compiling and Installing from SRPM

Build RPM packages like this: rpmbuild --define="kversion \`uname -r\`" --rebuild linux-gpib-kmod-{ver}.src.rpm rpmbuild --rebuild linux-gpib-{ver}.src.rpm

After that, see above.

###### Configuration

###### Editing /etc/gpib.conf

Edit as root (e.g., vi /etc/gpib.conf). Change the board_type = "ni_pci" line to match the device you are using.

For example, for a National Instruments USB-GPIB-HS, it should be board_type = "ni_usb_b".

###### For PCI or PCI Express GPIB Boards

You need to add entries like the following to /etc/modprobe.d/modprobe.conf.local: alias char-major-160 gpib_common alias gpib0 tnt4882 install tnt4882 PATH=/sbin:/usr/sbin:/usr/local/sbin:\$PATH;modprobe --ignore-install tnt4882;sleep 3;gpib_config --minor 0

###### For USB GPIB Devices

No special configuration is needed, but if there are problems, try running /usr/sbin/gpib_config --minor 0 as root.

##### (Only if needed) Installing the National Instruments DAQmx Driver

Download the DAQmx 8.0.2 ISO and extract its contents to an appropriate location.

Install it as follows. As root: cd (NIDAQ802 directory) chmod +x INSTALL LANG=C ./INSTALL /usr/local/bin/updateNIdrivers

The last command must be run every time the kernel is updated.

###### RTSI Configuration (When Using Multiple PCI/PCIe DAQ Devices in Synchrony)

See: http://zone.ni.com/devzone/cda/tut/p/id/4620

Export the configuration with nidaqmxconfig --export daq.config, then add the following to daq.config: \[DAQmxRTSICable RTSICable0\] RTSI.ConnDevs=Dev1,Dev2

Import the configuration: nidaqmxconfig --import daq.config

If successful, “Operation Successful” will be displayed.

###### SELinux Policy Configuration

Either set it to permissive in the settings utility,

or check allow_execstack.

In the GUI, go to “Administration” → “SELinux Management”. Requires system-config-selinux to be installed.

###### Kernel Command Line Configuration

Edit /boot/grub/grub.conf as root.

Add the following to the end of the kernel line: iommu=off vmalloc=256M This disables IOMMU for I/O virtualization and increases memory for the kernel.

If the system has more than 4 GB of memory, also add: mem=4096M

Reboot.

The DAQmx driver is really troublesome.

### KAME Installation

#### Installing from Source Code

KAME is distributed as source: `kame-<version>.zip` (or `.tar.bz2`), which
`tools/mkzip.sh` makes from a clean copy of the tree. The version comes from
`VERSTR` in `kame.pri`, which is the one place it is written.

RPM packages are no longer built. `kame.spec` and `tools/mkrpm.sh` were
removed in 9.0; earlier releases still have them if you need to package an
older version.

##### Without Creating a Package

Create a build directory.

cd into that directory and run cmake ../(source directory), then make; make install. However, this is not recommended because it mixes with package-managed files.

udev configuration is required for serial ports and linux-gpib.

## Installation on Windows

#### Installing from Binary (Easy)

For x86 64-bit

Install Qt 6.10 or later (including the llvm-mingw64 configuration). https://www.qt.io/

Several Qt versions may coexist: the launcher takes the highest one it finds and caches the choice in qtdir.txt. To pin a different one, put the full path of that kit's Qt6Core.dll in qtdir.txt. If your Qt is somewhere unusual, set QTROOT to the folder holding the version directories (e.g. `set QTROOT=D:\Qt`), which also skips the search entirely.

When using NI GPIB, install the National Instruments 488.2 driver. KAME uses it wherever it is installed. Without it, KAME opens an NI USB-GPIB adapter by itself, but only one bound to WinUSB (e.g. with Zadig) instead of NI's driver.

When using DAQmx, install the National Instruments DAQmx driver (without removing ANSI C support).

Extract kame-win32-llvm64\*\*\*.zip and launch from kame.bat. Note: numpy and drivers that use it are not available unless launched from kame-msyspython.bat (described below).

When using Thamway USB devices, copy fx2fw.bix, slow_dat.bin, and fullspec_dat.bin into the execution folder. You need to install Cypress's cyusb3.sys. Alternatively, zadig + libusbK may also work.

To use Python installed via MSYS2 instead of the bundled one, launch from kame-msyspython.bat. It looks for the MSYS2 environment with the Python that kame.exe was built with, and says so if there is none.

If using Jupyter etc., install as needed via MSYS2 etc.: pacman -S mingw-w64-ucrt-x86_64-python-qtconsole pacman -S mingw-w64-ucrt-x86_64-python-jupyter_notebook pacman -S mingw-w64-ucrt-x86_64-python-scipy

For 32-bit (obsolete)

First install Qt 5.7 (including the MinGW 32-bit configuration; must not contain multiple versions). https://www.qt.io/

If startup fails due to multiple Qt versions, edit qtdir.txt to keep only lines for 5.7 or later.

When using GPIB, install the National Instruments 488.2 driver (without removing ANSI C support or Direct Entry).

When using DAQmx, install the National Instruments DAQmx driver (without removing ANSI C support).

Extract kame-4\*\*-win32.zip and launch from kame.bat.

On older machines that do not support OpenGL 2.1, graphs cannot be displayed correctly. If KAME crashes on startup or when opening a graph on an old Intel integrated graphics machine, update the graphics driver, then in the settings dialog turn off “Triple Buffer” and set “Depth Buffer” to 16-bit.

When using Thamway USB devices, copy fx2fw.bix, slow_dat.bin, and fullspec_dat.bin into the execution folder.

#### Installing from Source Code (ZIP)

First, set up the binary version as described above.

For x86 64-bit

Next, several libraries need to be prepared.

Install msys2 to the default path c:/msys64.

First, update it.

pacman -Syuu

Then install the following.

pacman -S make

pacman -S mingw-w64-ucrt-x86_64-zlib

pacman -S mingw-w64-ucrt-x86_64-fftw

pacman -S mingw-w64-ucrt-x86_64-gsl

pacman -S mingw-w64-ucrt-x86_64-eigen3

pacman -S mingw-w64-ucrt-x86_64-pybind11

pacman -S mingw-w64-ucrt-x86_64-libusb

pacman -S mingw-w64-ucrt-x86_64-python-numpy

pacman -S mingw-w64-ucrt-x86_64-ruby

If Qt5 is installed (e.g., because of Jupyter-qtconsole), uninstall it before building (or -S after building): pacman -Rdd mingw-w64-ucrt-x86_64-qt5-base

These are packages of MSYS2's UCRT64. MSYS2 has deprecated MINGW64 (mingw-w64-x86_64-\*) and dropped most of them from it; a C:\msys64\mingw64 that was set up earlier with all of them is still used if ucrt64 has not. Clean a build folder of 9.1 or before, then build; kame.exe is not linked again by itself.

Open kame.pro in Qt Creator and build with the llvm-mingw64 configuration. When cloning from git, set autoCRLF=false (turn off automatic line endings); otherwise errors related to line endings will occur in .py files etc.

Run or start debugging from Qt Creator. In Projects \> Run settings, uncheck “Add build library search path to PATH”. To use pdb etc., run in Terminal. Also set the environment variable PYTHONHOME=c:\msys64\ucrt64 etc. Set the PATH like: C:\Qt\6.x.x\llvm-mingw_64\bin;C:\msys64\ucrt64\bin;C:\msys64\ucrt64\lib;C:\msys64\usr\bin;%PATH%, with Qt's own bin first, because MSYS2 may have another Qt 6. If not setting PATH, run C:\msys64\ucrt64\bin\python.exe tools\deploy_runtime.py \<folder\>, which copies the DLLs and the Python library that kame.bat needs to the folder containing the executable (usually build/build-kame-\*\*\*-Debug/Release).

If launching from kame-msyspython.bat, environment variable settings are not required.

To use the Kansai dialect localization, copy kame_ja.qm to the folder containing the executable. Also, create a folder named Resources in the executable folder and copy kame/script/rubylineshell.rb and pythonlineshell.py there, or the Line Shell will not work. For Jupyter notebook, also copy the two files in kame/script/notebook into the Resources folder.

For 32-bit (obsolete)

Next, several libraries need to be prepared.

fftw-3.3.4-dll32.zip (similarly, extract to one directory above the KAME source directory, with directory name fftw3) http://www.fftw.org/download.html

Download and install Ruby and msys (http://www.mingw.org/) from appropriate sources, and add ruby to your PATH. Also extract the ruby-2.2.\* source into the directory one level above with the name ruby. Then launch msys.bat, add mingw to the PATH in the ruby source directory (e.g., PATH=\$PATH:/c/QT/Qt-(version)/Tools/mingw4(version)\_32/bin), and run CFLAGS="-g0 " ./configure --enable-shared --disable-rubygems; make to build the Ruby DLL. Even if errors appear during the build, it is OK as long as the DLL is created. For zlib, download the “Compiled DLL” from http://www.zlib.net/ and extract it to the directory one level above with the name zlib.

For GSL, a newer version is required and must be compiled. Download gsl-2.4.tar.gz from http://www.gnu.org/software/gsl/, extract to one level above with directory name gsl, and run ./configure; make in the same way as Ruby above. Then copy ./libs/libgsl-23.dll and cblas/.libs/libgsl-cblas-23.dll to the execution folder.

Open kame.pro in Qt Creator and build with the mingw32 configuration. When cloning from git, it is safe to set autoCRLF=false.

To run, copy zlib1.dll (from C:\Program Files\*\GnuWin32\bin), libgsl.dll, libgslcblas.dll (from gsl), libfftw3-3.dll (from FFTW3), and msvc\*-ruby\*.dll (from ruby) to the folder containing the executable (usually build-kame-\*\*\*-Debug), then run or debug from Qt Creator.

To use the Kansai dialect localization, copy kame_ja.qm to the folder containing the executable. Also, create a folder named Resources in the executable folder and copy kame/script/rubylineshell.rb there, or the Line Shell will not work.

# Running

Normally the UI is in Kansai dialect Japanese; running LANG=C kame starts it in English.

Error logs are saved to /tmp/kame.log (on Windows, the execution folder), so check there if problems occur.

## Basic Operation

![](media/image2.png)

(First time) In the “Driver” tab, add the driver corresponding to your instrument using “New”. The new driver’s settings window opens by itself. (Loading a .kam file does not open them, as there would be one window per driver.) The dialog’s search box narrows the list as you type; each word you type must appear in the driver’s description or in its type name, so “agilent dmm” is enough to find one. The first match is selected as you type, so pressing Enter creates it.

(Subsequently) Load the saved .kam file via “File” → “Open”.

In the “Interface” tab, click “Start” for the driver. (After you add a driver that talks to an instrument, this tab comes to the front by itself, since its port must be set first.) For GPIB/serial port etc., specify the address (port) in advance (see the chapter below).

Clicking on the driver name in the “Driver” or “Interface” tab opens the driver-specific settings window. (Some drivers do not have a settings window.)

“Scalar Entry”. This tab is used to save several measured values over time to a data file — for example, temperature and voltage. Setting “Delta” to positive outputs one line when the change exceeds that value. Setting it to negative outputs one line every time a new value is read. Clicking on a corresponding value shows a time-axis chart.

“Graph”. Create as many X-Y-(Z) graphs as needed. Values are selected from “Scalar Entry”.

“File” → “Save” saves most settings to a .kam file. Do this regularly.

### Window Layout

KAME spreads its work over several windows: the main window in the middle of the screen, and two toolboxes — “West” (Driver, Graph, Calibration Table, Node Browser) and “East” (Interface, Scalar Entry, Record Reader) — floating against the left and right screen edges.

These windows get out of the way by themselves. A toolbox you are not pointing at shrinks against its screen edge until only its column of tabs is left, and grows back to full width as soon as the pointer touches it. The main window does the same downwards: it keeps its top edge, so the menu bar and the pane tabs never move, and rests at half height. Since the shrunken toolbox is the toolbox itself, its tabs still work — pointing at a tab brings up that pane, so a resting toolbox reads as a menu of its panes.

A window will not shrink away while you are using it. It stays as it is while a drop-down list is open, while a mouse button is held down, and while it holds the keyboard — that is, after you have clicked into it and are typing. Only after you click elsewhere does it fold up again.

A form, chart or graph you open that a pinned toolbox would cover releases that toolbox's pin, since a toolbox always stays on top: it folds away at once, and the window comes up where it was. Point at it to bring it back, or pin it again with its tab.

To keep a window open regardless, click the tab of the pane already in front: that pins it, and clicking that tab again releases it. (Clicking any other tab just switches panes, as usual.) The same switches are in the “View” menu as “Auto-hide West Toolbox”, “Auto-hide East Toolbox” and “Auto-hide Main Window”, and the “View” menu also lists every pane by name, which is the way to bring back a toolbox that has been minimized or hidden.

Where you leave the four placed windows — the main window, both toolboxes and the message log — is remembered, and the next run puts them back there. The place is kept relative to the edges of the screen, so a toolbox against the right edge comes back against the right edge of a screen of another width, and one under the menu bar comes back under a menu bar of another height. When a screen changes while KAME is running — another resolution, a display plugged or unplugged, or Chrome Remote Desktop switching the resolution for a moment — the windows the system pushed about are put back once the screen has kept still for a second. So are “View” → “Appearance”, the graph theme and the folder each kind of file was last taken from. Whether a toolbox was pinned is not: every start comes up with all three windows auto-hiding.

The windows that belong to a *measurement* — driver forms, charts, graphs — are remembered per measurement file, and only when you save it: see “File” → “Save”.

### Text Box Operations

To prevent typos and adverse effects on instruments, most settings are not applied until you press the Enter key. Text turns blue while editing. If an incorrect format is entered, it turns red. Selecting another location without pressing Enter discards the input and shows the original value.

In most cases, values in text boxes can be controlled from Ruby scripts.

### Graph / Chart Operations

![](media/image3.png)

Even 2D graphs are rendered semi-transparently in 3D space.

Left double-click to open a detailed dialog.

Right double-click to show operation hints.

Left-click and drag to select a range in the plot to zoom in (auto-scale is stopped).

Right-click in the plot to return to auto-scale.

Use the scroll wheel in the plot to zoom.

Right-click and drag on an axis to zoom that axis (auto-scale is stopped).

Right-click on an axis to auto-scale that axis.

Use the scroll wheel on an axis to tilt in 3D.

Hold middle button and move to rotate freely in 3D.

Middle-click to reset the viewpoint.

When saveable data is available, a file bar appears at the top or bottom. Click the folder icon to select the file to save to. However, data is not saved at that moment — data at the instant you click “Export” is appended to the file. The icon changes after the first write.

Graphs with a “Math” button have analysis tools available. Results appear in Scalar Entry, but with a slight delay after the driver record time.

## Command Line Options

Normally not needed.

### --logging

Also logs communication content etc. Same as selecting “Enable Logging” from the menu.

### --nomlock

Never use mlock (does not lock KAME’s memory pages into RAM).

### --moduledir \<path\>

Adds a path for loading modules. Convenient when installed from source code.

### --appearance \<system|light|dark\>

Overrides, for this run only, what “View” → “Appearance” was last set to.

## Menu Items

### File

#### Open

Loads a `.kam` or a `.kamj`. The contents of a `.kam` are Ruby scripts, so a script execution window opens in the center, and any errors are displayed in red. From a `.kamj` (a journal) only the dump at its head is applied — the settings as they were when the journal was opened. Replaying a run against its raw records is the Journal Reader's job, not this one.

The dialog opens in the folder a measurement was last taken from, and “Open Recent” lists the files opened lately. Opening a file also puts its driver forms, charts and graphs back where they were when that file was last saved.

#### Save

Saves all currently open drivers and some other settings, to a `.kam` or a `.kamj`. Internally, a snapshot is saved of all nodes controllable from a script that have the save attribute set. A `.kamj` written here is a journal with a head and no body, which is what a settings file is; the same reader opens it and a saved run alike.

Saving is also when KAME notes which driver forms, charts and graphs are open and where, against the file being saved; opening that file later brings them back. This happens only on “Save”, deliberately — not when quitting or closing — because by then the windows you were done with have usually been closed already, which is the worst moment to record where you like them. Save with the windows arranged as you want to find them.

#### Close

All drivers and calibration tables are deleted. Be careful not to press this accidentally.

#### Enable Logging

Communication logs with instruments, and node addition/deletion information, are also saved to /tmp/kame.log (kame.log in the execution folder on Windows). As this consumes disk space, stop it when not needed. With this active, adding a driver shows a “DUMMY” option in the interface. The dummy port can dump sent data to a file without actual communication.

#### Quit

Cancelled during measurement. Don’t forget to save.

### Measurement

#### Stop

Stops all measurements. Be careful not to press this accidentally.

### Script

#### Run

Loads a Python/Ruby script for automated measurement. Standard file types are .py/.seq. See the separate chapter for how to write scripts. Standard (error) output is saved to (filename).log in the same folder.

#### New Line Shell

Opens a window where you can type Python/Ruby scripts one line at a time. One window is already open at startup.

#### Launch Jupyter notebook

If Jupyter notebook is installed, calls it as a client to KAME’s embedded IPython and displays it in the default browser. The client’s Stop button does not function, so use sleep() instead of time.sleep() inside cells, and stop via the KILL button in KAME.

### View

Lists every pane by name — the same as clicking on the tabs, and the way to bring back a toolbox that has been minimized or hidden — together with the “Auto-hide …” switches described under “Window Layout”.

“Appearance” chooses “System” (follow the desktop), “Light” or “Dark”; the window changing color is the confirmation. “Theme Color of Graph” chooses “Night” or “Daylight” for the graphs. Both are remembered.

### Help

Not provided. Please refer to this manual.

## Message Window

Located at the far left since startup. Major messages, warnings, and errors are displayed here. More detailed information is recorded to standard output and /tmp/kame.log (kame.log in the execution folder on Windows).![](media/image4.png)

## Tabs

#### Driver

![](media/image5.png)

Drivers can be added or removed. Clicking on a driver name in the driver list opens the driver-specific settings window. The record time shows the time when the last data worth recording was received from the instrument.

Pressing “New Driver” opens the following window, where you can name and create the required driver. The name is difficult to change later, so choose carefully.  
![](media/image1_t.png)

##### Journal

Names and starts the recording of a run, and shows where the always-on session journal is going. See [Measurement Journal](#measurement-journal) for what the two files hold and what they cost.

#### Graph

![](media/image6.png)

Generates 2D/3D graphs. Select X/Y/Z axes from items in “Scalar Entry”.

Data older than the set number of points is removed from the graph.

<span dir="rtl">“Live” shows all data recorded in memory; “Stored” shows data recorded to disk via the Text Writer.</span>

#### Calibration Table

![](media/image7.png)

Used to define calibration data for thermometers. Currently, the definition file must be written manually as a Ruby script. Samples are in the kame/Measurements folder. Spline curve interpolation or Chebyshev polynomial definition are available.

Press “View” to display the calibration curve.

#### Node Browser

![](media/image8.png)

All data in KAME is managed in a tree structure. When controlling from Ruby scripts, access is done like: Measurement\["Drivers"\]\["driver1"\]\["foo"\].value=1.0. This tab shows how input items on screen are accessed in Python/Ruby. Script samples are in the kame/Sequences folder.

#### Interface

![](media/image9.png)

When a driver requires a communication path to an instrument, configuration items and Start/Stop buttons appear here. Usually one per driver. Set “Device”, “Port”, and “Address” correctly.

For serial ports: with RS-232C, an address is not required, but the port must be specified as a device file such as /dev/ttyUSB0 (Linux) or /dev/tty.usbserial (Mac). For RS-485, set the slave address. Right-click the port field to see candidates.

For NI488 GPIB: if there is only one board, “Port” can be left blank. For a Prologix USB-GPIB converter, set the port the same as for a serial port.

For TCP/IP: set “Port” to (IP address):(port number).

#### Scalar Entry

![](media/image10.png)

A list of numeric results recorded from drivers is displayed.

Clicking on a corresponding value shows a time-axis chart. Chart operations are the same as graphs, except the time axis cannot be auto-scaled.

##### Text Writer

Outputs “Save”-specified values to a text file, one line per entry, space-separated. Line endings are LF. No output unless “Write” is checked.

The timing of when one line is output is specified by “Delta”. Setting “Delta” to positive outputs one line when the change exceeds that value. Setting it to negative outputs one line every time a new value is read for that item.

To reorder items, hold CTRL and drag by the number.

##### Logger

Outputs all values to a text file, one line at specified intervals, space-separated.

#### Journal Reader

![](media/image11.png)

Plays back a recorded run: it feeds each raw record to the driver that produced it, which analyses it again. Open either half of a run — the journal (`.kamj`) or the raw stream (`.kamb`) — and the other is found automatically. See [Measurement Journal](#measurement-journal).

“Speed” sets how fast records are fed. The slider is the position in the file, by size rather than by time; drag it to go elsewhere and playback resumes at the first whole record after that point. The field beside it shows when the record being shown was recorded.

# Measurement Journal

KAME writes down what it was set to and what it did, without being asked.

## The two files of a run

A run is one name and two files. Type a name in **Logbook** in the Driver tab
and tick **Write**, and you get that name with two extensions:

| file | holds |
|---|---|
| `.kamj` | the settings as they were when the run began, and every change to them afterwards — what you set, and what the instruments reported |
| `.kamb` | the raw records behind those readings, exactly as the drivers captured them |

The tier below the name chooses whether the second file is written at all:

| tier | cost |
|---|---|
| **Settings only** | ~11 MB/hour at 144 readings a second |
| **Settings + raw records** | ~10 GB/hour |

Both are gzip. `.kamj` is JSON Lines inside, so `zgrep` and `zdiff` read it
with no tool at all — which is most of what a provenance file is for ten
years from now. Neither name says `.gz`, for the same reason `.docx` and
`.epub` do not.

Every value is written twice where it matters: as the text you would read,
and — for a number — as the exact eight bytes it was. A settings file that
rounds makes both a spurious difference and a reproduction that used a
different number.
A file that exists is **continued**, never written over. Switching **Write**
off and on again with the same name appends to both files, and a fresh dump
marks the resumption, so a replay knows what changed meanwhile -- the tier
may change there too. The same holds for a file from an earlier session or
another run: the new records simply follow the old ones, as a journal always
has the newest last, so choose the name with that in mind.

## The session journal

Whether or not you are recording a run, KAME journals the **session** to its
own directory (the path is shown beside the switch). A session in which you
forgot to save is no longer a session with nothing to show.

It stays small — a few tens of KB — because it keeps everything *you* did in
full but records an instrument's readings only after that reading has been
quiet for a while. The checkbox turns it off for a rig with no disk to spare.

## Replaying a run

Open either file in the **Journal Reader** and the other is found: a journal
names its raw stream in its own header, and a raw stream is matched to the
journal beside it by name.

**Which file you open is the choice you are making:**

| you open | you get |
|---|---|
| the `.kamj` | the settings of that moment — the state the run began in, and every change to it as playback reaches the time it was made |
| the `.kamb` | the records alone, re-analysed with the settings in the tree now |

Both play the same records; the pair is found either way. The second is not a
degraded case — running a whole recording through again with one parameter
changed is the normal thing to want.

Only what a person asked for is put back. A driver reporting its own progress
through the same node — 37 on its way to the 100 you asked for — is recorded
but never restored, because the driver that owns it would contradict it on
its next record. Readings are never restored at all. A value typed into a
form, set by a script or a notebook cell, or restored by loading a `.kam`
counts as asked for; a value a driver wrote does not — the journal tells the
two apart by the thread that wrote them.

**Drivers the journal names are created if this KAME does not have them**,
with the type each was created as. Values alone would be useless: a path
means nothing on a tree that never held it. Opening the journal reads it once
through for those names, including the drivers a run created while it was
running — a session journal's are nearly all of that kind.

A setting is left alone when the driver that owns it is **running** — its
interface open — because that is the only way a restored value reaches an
instrument. Everything else is put back: an analysis parameter, a setting of
a driver that is stopped, anything outside the drivers. KAME says how much it
held back. **File > Open Measurement** is the deliberate way to push a
recorded setup at live instruments.

**Follow raw records** decides whether the records are fed to the drivers at
all. Untick it and the same transport walks the settings history alone.

### A journal with no raw stream

A session journal, and a run recorded as "Settings only", have no records to
re-analyse — but they still hold everything that was set and when. Open one
and the same transport walks *that*: each step is one instant of the history,
and the tree follows it.

This is also what **Follow raw records** unticked does to a run that has one.
Opening the raw stream instead of the journal leaves the tree untouched: the
position and the time still move, so a history can be read without being
replayed.

Playback stops when it reaches the end. It does not start over — with a
journal attached that would put the whole tree back to the beginning of the
recording without saying so.

### Reading beside a measurement

A second KAME can read a journal while the first one measures. As it starts,
it finds the first one's lock file, `~/.kame.lock`, and asks what to do:
choose **Lock Mode**. A KAME in lock mode keeps no session journal, writes its
log under a name of its own, and leaves the MCP connection files to the other
KAME. Its title bar says "lock mode". (On macOS, start the second one with
`open -n` followed by the path to the application. Double-clicking the
application brings forward the KAME that is already running.)

Replay does not touch the instruments, but a measurement file opened in the
second KAME would, so leave the instruments to the first.

## Recovering from a crash

Both files are flushed once a minute, so a KAME that is killed loses at most
the last minute of either. A KAME that crashed also leaves its lock file
behind, and the next one to start asks about it as if another KAME were
running: with none running, choose **Recreate Lock File**. A raw stream can also be read from the middle: each
record begins with a marker and a check word, so a reader can find where
records start without reading the file from the beginning.

# Driver-Specific Settings

## DC Source

YOKOGAWA 7651 DC source (GPIB)

ADVANTEST TR6142/TR6144/R6142/R6144 DC source (GPIB)

MICROTASK/Leiden Triple Current Source (GPIB)

Optotune ICC4C-2000 lens current controller (Serial Port)

When using the 7651, it is safer to start it before other instruments.

![](media/image12.png)

Scripting nodes: `Output` (on/off), `Value` (output setting), `Function`, `Range`, `Channel` (combo choices are model-specific — read them from the node tree).

## Digital Multimeter (DMM)

Keithley 2000/2001 DMM (GPIB)

Keithley 2851A nanovolt meter (GPIB)

Keithley 2182 nanovolt meter (GPIB)

HP/Agilent 34420A nanovolt meter (GPIB)

HP/Agilent 3458A/3478A DMM (GPIB)

Keithley 6482 picoammeter (GPIB)

SANWA PC500/510/520M/PC5000 DMM (IR SerialPort)  
![](media/image13.png)

“Wait” sets the readout interval.

Values are sent to Scalar Entry.

Scripting nodes: `Function` (combo, model-specific), `WaitInms` (readout interval [ms]). Readings are read from the driver’s Scalar Entry, not a node.

## Digital Storage Oscilloscope (DSO)

Tektronix DSO (GPIB)

Lecroy/Iwatsu DSO (GPIB)

DSO on NI-DAQ M,S series (NI-DAQmx)

Thamway A/D conversion DV14U25 (USB)

Digilent WaveForms AIN DSO (USB)

Thamway PROT3 streaming DSO (TCP/IP, USB)

![](media/image14.png)

Set the vertical axis as full scale “F.S.” (not /DIV) and the horizontal axis as total “Width” (not per division).

For drivers that continuously acquire to a PC, a trigger source with time synchronization (such as the NMR pulser) calculates the trigger position in software.

Setting “Single Sequence” repeats accumulating the number of “Averages” and then clearing.

Setting “Display Mode” to “Averaging” is convenient as it updates the display as appropriate, but places a heavy load on GPIB and CPU. In “Single Sequence” mode, setting it to “Sequence” only displays when the specified number of averages is reached.

“Digital Filter” applies an FIR (Finite Impulse Response) filter. It applies the band specified by “Center Frequency” (fc) and “Band Width” (bw) to each channel, passing frequencies from fc−bw/2 to fc+bw/2. FIR processing is performed quickly via convolution.

Scripting nodes: `Average` (count), `SingleSequence`, `TrigSource`, `TrigFalling`, `TrigPos`, `TrigLevel`, `TimeWidth` (total horizontal width [s]), `VFullScale1`…`VFullScale4` (full scale, not /div), `VOffset1`…`VOffset4`, `RecordLength`, `Trace1`…`Trace4`, `FetchMode`, `ForceTrigger`/`Restart` (touchables), and the FIR set `FIREnabled`, `FIRBandWidth`, `FIRCenterFreq`, `FIRSharpness`.

## Function Generator

NF WAVE-FACTORY (GPIB)

LXI 3390 arbitrary function generator (LAN)

![](media/image15.png)

Control parameters (node names for scripting in parentheses):

- Output (`Output`) — turn the output on/off.
- Waveform (`Waveform`) — `SIN`, `SQU`, `RAMP`, `PULS`, `NOIS`, `DC`, `USER`, `PATT`.
- Frequency (`Freq`) [Hz], Amplitude (`Ampl`) [V], Offset (`Offset`) [V].
- Duty (`Duty`) [%] — duty cycle for the square wave, and for the pulse
  wave when Pulse Width is left at 0 (see below).
- Pulse Width (`PulseWidth`) [s] — for the `PULS` waveform. Width and
  Duty are two mutually exclusive ways to specify the pulse shape, so a
  **sentinel applies: `PulseWidth = 0` means “specify the shape by Duty
  instead.”** Enter a non-zero width to drive the pulse by width.
- Pulse Period (`PulsePeriod`) [s] — for the `PULS` waveform.
  **`PulsePeriod = 0` means “follow Frequency” (period = 1/Freq);** enter
  a non-zero value to override the period independently of Freq.
- Burst (`Burst`) — enable burst mode. Burst Phase (`BurstPhase`) [deg].
- Burst Cycles (`BurstCycles`) — number of cycles per burst.
  **`BurstCycles = 0` means INFinity** (continuous). With a BUS trigger
  source and infinite cycles, KAME issues a software trigger when the
  output is enabled.
- Trigger Source (`TrigSrc`) — `IMM`, `EXT`, `BUS`.

On connection KAME reads the instrument’s current waveform, frequency,
amplitude, offset, duty, burst state/phase/cycles and trigger source back
into these nodes; Pulse Width and Pulse Period start at 0 (the
Duty/Frequency-driven defaults) so that later Frequency changes keep
taking effect.

## Level Meter

Oxford ILM Helium levelmeter (GPIB, SerialPort)

Cryomagnetics LM-500 levelmeter (GPIB)

No settings window.

Values are sent to Scalar Entry.

## Lock-in Amplifier / Capacitance Meter

Stanford Resrearch SR830 lock-in amplifier (GPIB)

NF LI5640 lock-in amplifier (GPIB)

Signal Recovery 7265 lock-in amplifier (GPIB)

LakeShore M81-SSM synchronous source measure (USB)

Agilent/HP 4284A LCR meter (GPIB)

Andeen-Hagerling 2500A capacitance bridge (GPIB)

![](media/image16.png)

“Acquisition Frequency” is based on the reciprocal of the time constant.

X/Y values are sent to Scalar Entry.

Scripting nodes: `Output` (reference oscillator output), `Frequency`, `Sensitivity`, `TimeConst` (combos), `AutoScaleX`, `AutoScaleY`, `FetchFreq` (the “Acquisition Frequency”). The measured X/Y are read from the Scalar Entry.

## Superconducting Magnet Power Supply

Oxford PS/IPS-120 magnet power supply (GPIB, SerialPort)

Cryogenic SMS10/30/120/150C magnet power supply (USB Serial Port)

![](media/image17.png)

Persistent switch heater control is automatic. Checking “Allow Persistent” turns off the heater when the field reaches the set value. Setting “Approach” to “Oscillating” sweeps the field with a 20% overshoot.

Pressing the “Settings” button opens the following screen.

![](media/image18.png)

To set limits on sweep rate and maximum field, enter “Maximum Field” – “Rate” pairs in ascending order as needed in “Sweep Rate Limits”.

<span dir="rtl">“Secondary Power Supply” is used to drive shim coils.</span>

<span dir="rtl">“Safe Conditions” monitors scalar entry values and ramps the field to 0 if they go out of range.</span>

Similarly, conditions for the persistent switch can be added.

<span dir="rtl">Enter the switch heater wait times in “Wait after Heater ON/OFF”.

Scripting nodes: setpoints `TargetField`, `SweepRate`, `AllowPersistent`, `Approach` (`Linear`/`Oscillating`); readbacks `MagnetField`, `OutputField`, `OutputCurrent`, `OutputVolt`, `Stabilized`, `PCSHeater`, `Persistent`, `Aborting`. To sweep the field from a script, set `TargetField` and poll `Stabilized` (its magnitude is the time-averaged error).</span>

## Signal Generator (SG)

KENWOOD SG7130/SG7200 signal generator (GPIB)

DSTech. DPL-3.2XGF (SerialPort)

HP/Agilent 8643/8644/8648/8664/8665 signal generator (GPIB)

Rhode-Schwartz SML-01/02/03/SMV-03 signal generator (GPIB, SerialPort)

Thamway PROT NMR Control (TCP/IP, USB)

Keysight/Agilent E44xB signal generator (GPIB, LAN)

LibreVNA signal generator (USB)

![](media/image19.png)

For PROT, NMR settings such as gain can be controlled.

Scripting nodes: `RFON` (output on/off), `Freq` [Hz], `OutputLevel`, `FMON`/`AMON` with `FMDev`, `AMDepth`, `FMIntSrcFreq`, `AMIntSrcFreq`; sweep control `SweepMode`, `SweepFreqStart`/`SweepFreqStop`, `SweepAmplStart`/`SweepAmplStop`, `SweepDwellTime`, `SweepPoints`.

**Safety — PROT output level (RF amplifier protection).** On the Thamway PROT, `OutputLevel` (the “Level”) drives the RF power amplifier. Once it is at **100 or above**, an automated agent must **not raise it past the most-recently-used value without confirming with the user** — track the last value actually used this session and treat any increase beyond it, in the ≥100 regime, as requiring explicit confirmation.

## Network Analyzer

HP/Agilent 8711/8712/8713/8714 network analyzer (GPIB)

Agilent E5061/E5062 network analyzer (GPIB)

Copper Mountain TR1300/1,5048,4530 Network Analyzer (TCP/IP)

DG8SAQ VNWA3E w/ custom dll network analyzer (TCP/IP)

Thamway T300-1049A Impedance Analyzer (SerialPort)

LibreVNA network analyser (USB)

![](media/image20.png)

Outputs marker values to Scalar Entry.

Scripting nodes: `StartFreq`, `StopFreq`, `Points` (combo), `Average`, `Power`; calibration touchables `CalOpen`, `CalShort`, `CalTerm`, `CalThru`. Marker values are read from the Scalar Entry.

## Thermometer / Temperature Controller

Cryocon M32/M62 temperature controller (GPIB)

LakeShore 218 temperature monitor (GPIB)

LakeShore 340 temperature controller (GPIB)

LakeShore 350 temperature controller (GPIB)

LakeShore 370 temperature controller (GPIB)

LakeShore 372 temperature controller (GPIB)

Picowatt AVS-47 bridge (GPIB)

Oxford ITC-503 temperature controller (GPIB, SerialPort)

Neocera LTC-21 temperature controller (GPIB)

Keithley 2700 DMM w/ 7700 scanner (GPIB)

OMRON E5\*C controller (Serial Port Modbus RTU 57600bps)

Scientific Instruments 9302/9304/9308 temperature controller (GPIB)

LinearResearch LR-700 resistance bridge (GPIB)

![](media/image21.png)

When “Thermometer” is selected, KAME converts resistance values etc. to temperature. The calibration curve can be checked in the “Calibration Table” tab.

Selecting “External Device” uses that DC source or flow control valve for PID control.

Values (resistance values etc. and temperature) are sent to Scalar Entry.

Although not displayed, the “Stabilized” node stores the time-averaged error of “Current Temperature” from “Set Temperature”.

Scripting nodes are grouped per control loop (each loop is a direct child node of the driver) and per sensor under the `Channels` list; the loop and channel node names are model-specific (a single-loop unit names its loop `Loop`, multi-loop units use names like `Loop1`/`Loop2` or `Loop#1`/`Loop#2`, and channel names follow the instrument, e.g. `A`/`B` or `1`/`2`) — read them from the node tree. Each loop exposes `TargetTemp`, `ManualPower`, `P`, `I`, `D`, `HeaterMode`, `PowerRange`, `Stabilized`, and `ExtDevice`/`ExtDCSourceChannel`/`ExtIsPositive` for control through an external DC source or flow valve. Each channel exposes its `Thermometer` selection, `Excitation`, and `Enabled`. To regulate temperature from a script, set the loop’s `TargetTemp` and poll `Stabilized`; temperatures and raw values are read from the Scalar Entry.

**Safety — raising temperature in a cryogenic experiment.** In a low-temperature setup, **raising `TargetTemp` above ~295 K (room temperature) requires explicit user confirmation** — warming a cold cryostat can boil off cryogen, stress seals/samples, or exceed equipment limits. Also note the loop **can overshoot by 10% or more**: a 300 K target may transiently swing to ~330 K, so never pick a target on the assumption that the setpoint is the peak — leave margin below any damage threshold. An AI may approach a higher temperature **only if it actively monitors the real temperature** (read the Scalar Entry / poll `Stabilized`) while waiting and is prepared to hold or back off — e.g. step `TargetTemp` up gradually and watch the reading converge at each step — rather than commanding a high target and walking away.

## Counter

Mutoh NPS digital counter (SerialPort)

No settings window.

Values are sent to Scalar Entry.

## Flow Controller

Fujikin FCST1000 Series Mass Flow Controllers (Serial Port 38400bps)

![](media/image22.png)

This is a mass flow controller driver.

Values are sent to Scalar Entry.

Scripting nodes: `Target` (flow setpoint), `Valve` (valve opening), `RampTime`, `Control` (regulation on/off), `OpenValve`/`CloseValve` (touchables), `Warning`/`Alarm` (status). The measured flow is read from the Scalar Entry.

## Motor Controller

OrientalMotor FLEX CRK motor controller (Serial Port Modbus RTU 57600bps)

OrientalMotor FLEX AR/DG2 motor controller (Serial Port Modbus RTU 57600bps)

OrientalMotor CVD2B/CVD5B motor controller (Serial Port Modbus RTU 57600bps)

OrientalMotor EMP401 motor controller (Serial Port)

SigmaOptics PAMC-104 piezo-assisted positioner (Serial Port)

Kamoer M1-STP peristaltic pump (Serial Port Modbus RTU 9600bps, RS485)

Micro CAM z/x/ϕ positioner

Two-axis sample rotator

![](media/image23.png)

This is a stepper motor driver.

“Active” sets excitation ON/OFF.

Values are sent to Scalar Entry.

Scripting nodes: `Target` (target position), `Active` (excitation on/off), `Speed`, `TimeAcc`/`TimeDec` (accel/decel), `CurrentRunning`/`CurrentStopping`, `StepMotor`/`StepEncoder` (steps per rev), `MicroStep`, `Round`/`RoundBy`, `PushingMode`; status `Ready`, `Slipping`; touchables `ForwardMotor`, `ReverseMotor`, `StopMotor`, `GoHomeMotor`, `Clear`, `Store`. The current position is read from the Scalar Entry.

To move from a script: make sure `Active` is true (excitation on), then **set `Target` — writing it starts the move** to that absolute position. Poll `Ready` (true once settled; `Slipping` flags a step-out fault) before reading the position from the Scalar Entry. `StopMotor` halts immediately (and resets `Target` to the current position); `GoHomeMotor` returns to the origin.

**Safety — read before moving a motor from a script or AI.** The reported `Position` is not always a true measured position. When `HasEncoder` is false the position is an **open-loop estimate** dead-reckoned from the step count, and some stages (e.g. the SigmaOptics PAMC-104 piezo positioner) **do not report a meaningful position at all**. A motor may also have a limited safe range, and moving it can be **irreversible** — there may be no way to recover the original, known-good position (a probe/coil can collide, a sample can be lost, an LC capacitor can run past its usable band). Therefore an automated agent must **not** jump a motor to an arbitrary `Target`. Instead: (1) confirm carefully with the user — the intended axis, direction, magnitude, and the safe range — before any motion; (2) move in **small increments**, watching another driver’s response (the tuning reflection, a signal amplitude, an optical reading, …) as feedback after each step, and stop the moment it diverges from the expectation; (3) never assume the move can be undone. For LC tuning specifically, prefer the Auto LC Tuner driver (which closes the loop on a network analyzer) over commanding the motors directly.

**Kamoer M1-STP peristaltic pump.** The pump is driven as a motor whose pump head turns 360° per revolution, so `Target` is the amount to pump in degrees: volume = `Position` / 360 × (ml per revolution, which you calibrate for the tube), e.g. through a calibrated entry on `Position`. `StepMotor` defaults to 60 so that `Speed` reads in rpm (up to 350). `ForwardMotor`/`ReverseMotor` pump continuously until `StopMotor`. The pump cannot report how far it has turned: `Position` is an open-loop estimate from the commanded revolutions and the elapsed time, and it drifts if the speed knob on the back overrides the speed KAME sets. `Slipping` shows the pump's abnormal-state flag; `GoHomeMotor` is not supported (there is no home sensor). **Wiring.** RS485 is on the 4-pin GX16 socket on the back, which it shares with the foot switch (pins 1 and 2); the cable needs a GX16-4 female plug. The pump names its lines as the RS485 standard does, where A is the inverting line: pin 4 is "A" and pin 3 is "B". That is the reverse of the many adapters that call Data+ "A", so connect pin 4 to the adapter's Data− and pin 3 to its Data+. Swapped, the pump still answers, but only to address 127 and with garbled replies; a reply only from address 127 therefore means the pair is reversed, not that the address is 127. In the pump's system menu, turn on "485 mode" with 9600 bps, no parity, 8 bits, and the address set in the driver (1 by default). Checked on a pump: every register, and continuous pumping by `ForwardMotor`/`ReverseMotor`/`StopMotor`. Not yet checked: a dose by `Target` and `Ready` at its end, and how the speed knob and `Speed` interact.

**`GoHomeMotor` is especially dangerous.** Homing drives the motor until a home sensor is reached — but if no home sensor is installed, **it never stops and the motor runs forever** (until something is damaged or the user intervenes). Crucially, **neither KAME nor the hardware can tell whether a home sensor exists** — only the user knows. So `GoHomeMotor` must be treated as unsafe by default: an automated agent must **never** issue `GoHomeMotor` without first explicitly asking the user to confirm that a home sensor is present on that specific axis.

## Vacuum Gauge

Pfeiffer TPG361/362 vacuum gauge (Serial Port)

## Turbomolecular Pump Controller

Pfeiffer Turbo molecular pump controller TC110 (Serial Port)

Scripting nodes: `Activate` (pump on/off), `Heating`, `Standby`, `StandbyRotationSpeed`, `MaxDriverPower`; status `RotationSpeed`, `Warning`, `Error`.

## PPMS Controller

Quantum Design PPMS low-level interface (GPIB, Serial Port 9600bps)

Controls the Quantum Design Physical Property Measurement System 6000 controller.![](media/image24.png)

For serial communication, it appears to be able to communicate simultaneously with MultiVu’s GPIB control. Set the unit to 9600 bps, no flow control, CR+LF line endings, bit length/parity/stop bits = “8,N,1”.

Values are sent to Scalar Entry.

## Camera / Spectrometer

IEEE 1394 IIDC camera (Firewire)

Euresys eGrabber CoaXPress camera (PCIe)

Hamamatsu camera via Euresys Grablink CameraLink (PCIe)

JAI camera via Euresys Grablink CameraLink (PCIe)

USB / built-in video camera (webcam): AVFoundation on macOS; Media Foundation on Windows; Qt Multimedia on Linux (built only when the Qt Multimedia module is installed)

OceanOptics/Insight USB spectrometer HR2000+/4000 (USB)

The Correlation 2D math tool compares a region of a camera image with a reference image of it and reports their normalized cross-correlation: 1 while the region looks as it did, lower when something covers it. Aimed at a printed pattern that a moving part would hide, it detects obstruction regardless of auto exposure. The reference is taken when the tool is created or its region changes, and on "Store Reference" in the tool's menu; it is not saved. A flat region gives NaN, which must be treated as a failure.

Image dumps (the Dump button under a camera image, or any 2D image) write one file per press: the FileName is a template, so `cam.png` becomes `cam_0001_20261010-021530.png`, `cam_0002_...` and so on, numbered on from the highest number already in the folder (a restart never overwrites) and written under a temporary name first, so a synced folder such as iCloud Drive never receives half a file. A `.dat` file name keeps the old behaviour of appending every dump as text to one file.

The webcam driver records 8-bit luminance. A webcam's output is gamma-encoded and auto-exposed, so treat it as a monitor (sample position, the view into a cryostat) rather than as a quantitative detector. The ROI tool crops in software, and a `FrameRate` below the camera's own rate thins frames out. Only the Continuous and Single-shot trigger modes exist. On macOS, exposure and gain are automatic only (`ExposureTime` 0 selects auto exposure). The first time the interface is turned on, macOS asks for camera permission; if it was refused, allow KAME in System Settings > Privacy & Security > Camera. On Windows, a manual `ExposureTime` is rounded to a power of two seconds (1/1024, 1/512, ... s), the unit of the UVC exposure control there, and `CameraGain` takes the camera's own gain scale (0 returns it to the default); a camera another application holds, or one refused under Windows Settings > Privacy & security > Camera ("Let desktop apps access your camera"), makes turning the interface on fail with that reason.

Camera scripting nodes: `CameraGain` (analog gain), `EMGain`, `BlackLevelOffset`, `ExposureTime`, `FrameRate`, `VideoMode`, `TriggerMode`, `TriggerSrc`; dark-frame handling `StoreDark`, `SubtractDark`, `AntiShakePixels`; display-only `AutoGainForDisp`, `GainForDisp` (these affect the displayed image, not the raw counts read by 2D math tools). Quantitative pixel data is obtained through 2D math tools, not `to_png()` — see Graph Math Tools / the API reference.

Spectrometer scripting nodes: `StartWavelen`, `StopWavelen`, `IntegrationTime`, `Average`, `TrigMode`, `DelayFromExtTrig`, `EnableStrobe`, `TimeToStrobeSignal`, `StrobeSignalDuration`, `AnalogOutput`; dark handling `StoreDark`, `SubtractDark`.

## Scalar Interlock

Scalar Interlock

Watches up to four scalar entries and, when one leaves its range, acts on up to six other drivers: stops motors, draws a Micro CAM's cutter back, switches off lasers, RF and outputs, closes valves, sets relay channels. Any scalar entry can be watched -- a driver's reading, a calibrated entry, or a 2D math tool such as Correlation aimed at a printed pattern that a stage hides when it goes too far.

Each condition trips when its value falls below (or rises above) its threshold for `Consecutive` samples in a row, when the value is NaN, or when the entry stops being updated for `WatchdogTimeout` seconds (also when no entry is chosen). A source that dies or cannot measure therefore holds the interlock tripped rather than letting moves through.

Each action row is a driver and an operation; the operation list shows what the chosen driver offers:

- "Stop motor" (motor drivers, `StopMotor`) -- sent again every 0.3 s while the motor reports not Ready.
- "Escape to home" (Micro CAM, `EscapeToHome`) -- the same as its Escape button: stops the program and every axis, then draws the cutter back to its home Z at full speed. Sent once. Do not give the CAM's own motors a "Stop motor" row in the same interlock: its re-assertion would halt the retreat. Escape to home stops them itself.
- "Laser off" (laser modules, `Enabled`), "RF off" (signal generators, `RFON`), "Output off" (NMR pulsers, function and arbitrary-waveform generators, DC sources; `Output`) -- switched off again if something switches them back on.
- "Close valve" (flow controllers, `CloseValve`).
- "Dump" (any driver with graphs) -- records what the driver showed at the trip: every graph of it whose FileName is set dumps once, camera images into numbered files.
- "Channel*n* off" / "Channel*n* on" (relay drivers) -- a relay can act on hardware without KAME's other drivers: cut a motor controller's power, close a shutter, open an external interlock loop.

Apart from Dump, which only records, the operations offered are those whose result is the safe state. Escape to home is the only one that moves something; for the CAM, a cutter drawn back is the safe state, provided nothing stands at its home Z. A DC source's "Output off" is safe for heaters and LEDs but not for an inductive load: switching a coil's current off abruptly induces a voltage spike. Superconducting magnet supplies are deliberately absent -- give the watched entry to the supply's own safe conditions (SafeCond1/2), which ramp it down slowly -- and so are turbo pumps, whose stopping vents the vacuum. An action row whose operation cannot be carried out (no driver, or the driver lacks it) holds the interlock tripped, so a broken action shows when arming rather than when it is needed.

A trip latches: the actions are carried out at once and re-asserted as described until `Reset` is pressed. Reset is refused while any condition still faults; the status line says what tripped and whether it has cleared. `Armed` is saved with the setup, so a loaded setup is armed again and trips until its sources are running. Measurement > Stop unticks `Armed` (the status says so); tick it again to resume watching. The `State` entry (0 disarmed, 1 armed, 2 tripped) records every change for charts and the journal.

It reacts within a few frames (about 0.2 s with a 30 fps camera and the default three samples) plus the target instrument's own response time. It is not a last line of defence -- KAME itself can stop running -- so keep hardware limit switches and hardware interlocks in place.

Scripting nodes: `Armed`, `Reset` (touchable), `Tripped`, `Status`, `Consecutive`, `WatchdogTimeout`; `Condition1`..`Condition4`, each with `Entry`, `Mode` ("Off", "Trip if below", "Trip if above") and `Threshold`; `Action1`..`Action6`, each with `Driver` and `Operation`.

**An automated agent must never reset, disarm or reconfigure a tripped interlock** to get an operation through: report the status to the user and let them clear it.

## Image Trigger

Image Trigger (saves camera frames)

Saves a camera's frames around events, unattended -- for watching a room or an experiment overnight. It shares the Scalar Interlock's conditions (up to two scalar entries, "Trip if below" / "Trip if above" a threshold), but behaves as a recorder rather than a safety device: when a condition holds for `Consecutive` samples in a row, the `FramesBefore` frames just before and the `FramesAfter` frames just after are saved, one frame every `Interval` seconds; then, after `HoldOff` seconds, it watches again by itself. A condition whose entry goes silent or reads NaN never fires it -- the status line reports it instead.

The watched entry is typically a 2D math tool on the same camera: Correlation for "something covered or changed this region", or a Python tool computing a motion or person-detection score.

Frames go to `FileName` as a numbered series, the format chosen by its extension: `cam.jpg` gives `cam_0001_20261010-021530.jpg`, `cam_0002_...`, each named with the time the frame was taken, numbered on from the highest number already in the folder, and written under a temporary name first so that a synced folder such as iCloud Drive never receives half a file. JPEG is 8-bit and lossy, about a tenth of the size -- the choice for watching. PNG keeps the camera's counts losslessly (8-bit for a webcam, 16-bit for a scientific camera) -- the choice when the images are data. `MaxFiles` 0 keeps everything; any other value deletes the oldest files of the series beyond it, which a folder that is never cleared needs.

The window shows the last frame saved (or that would have been, with no `FileName`), with its event number and time, so a threshold can be tuned by watching what it catches; `Gamma` there only affects linear (16-bit) counts. Only one frame per `Interval` is held in memory, so saving frames from before an event costs a few frames' worth, not seconds of video. The `Events` entry counts events for charts and the journal. `Armed` is saved with the setup; Measurement > Stop unticks it.

Scripting nodes: `Armed`, `Status`, `Camera`, `Condition1`..`Condition2` (each with `Entry`, `Mode`, `Threshold`), `Consecutive`, `HoldOff`, `FramesBefore`, `FramesAfter`, `Interval`, `FileName`, `MaxFiles`.

## Laser Module

Coherent Stingray laser diode driver (Serial Port)

Newport/ILX LDX-3200 laser diode driver (Serial Port)

Newport/ILX LDC-3700(C) laser diode controller (Serial Port)

Scripting nodes: `Enabled` (emission on/off), `SetCurrent`, `SetPower`, `SetTemp`, and `Status` (readback). Not every model honours every setpoint (current- vs. power- vs. temperature-controlled).

## NMR Pulser

NMR pulser on NI-DAQ M series (NI-DAQmx)

NMR handmade pulser on H8 (SerialPort)

NMR handmade pulser on SH2 (SerialPort)

NMR pulser Thamway N210-1026 PG32U40 (USB)

NMR pulser Thamway PG027QAM (USB)

NMR pulser Thamway N210-1026S/T (GPIB, TCP/IP: experimental)

Also see the appendix for DAQmx.

![](media/image25.png)

Scripting nodes (times are in this driver’s display units — match what the UI shows): `Output` (gate the sequence on/off), `RTMode` + `RT` (repetition/rest time, see below), `Tau`, `PW1`/`PW2` (π/2 and π pulse widths), `CombMode` + `CombNum`, `CombPW`, `CombPT`, `CombP1`/`CombP1Alt` (saturation comb), `EchoNum` (≥2 makes a CPMG train), `DrivenEquilibrium`, `ConserveStEPhase`. Phase cycling: `NumPhaseCycle`, `FirstPhase`, `InvertPhase`. QAM/level controls (QAM-capable pulsers only): `MasterLevel`, `P1Level`/`P2Level`/`CombLevel`, `QAMOffset1`/`QAMOffset2`, `QAMLevel1`/`QAMLevel2`, `QAMDelay1`/`QAMDelay2`, `DIFFreq`. Q-switch: `QSWDelay`, `QSWWidth`, `QSWSoftSWOff`, `QSWPiPulseOnly`. The per-port function assignment and the additional QAM settings live behind `MoreConfigShow` (a touchable that opens the extra panel in the UI). `PulseAnalyzerMode` and the `ODMR*` nodes (`ODMRSaturationPW`, `ODMRReadPulseSetupTime`, `ODMRReadPulseHoldTime`, `ODMRReadTimeOriginShift`) configure ODMR read pulses.

**Safety — RF amplifier / probe protection.** Unless the user explicitly directs otherwise, an automated agent must keep within these duty limits (excess average RF power can destroy the power amplifier or the probe). Node units: `Tau`, `PW1`, `PW2`, `CombPW` are in **µs**; `RT` is in **ms**.
- **Pulse widths** (`PW1`, `PW2`, `CombPW`) must not exceed `min(Tau × 0.3, 15)` µs — i.e. at most 30 % of `Tau`, and never more than 15 µs.
- **Repetition time** (`RT`) must not be set **below 15 ms**.

For standard pulsers not supporting QAM, the relevant parts (intensity, waveform, etc.) cannot be changed.

The graph on the right shows digital waveforms. Selecting a row shows the waveform for the selected range.

Setting “RT Mode” to “Fix Rep. Time” sets the repetition time of the Saturation (Comb) Pulse or 1st (Pi/2) Pulse to the “Rep/Rest” time regardless of P1. With “Fix Rest Time”, it waits for the “Rep/Rest” time after 2τ or the last pulse.

The reference for pulse time intervals etc. (“Tau”, “P1” etc.) is the center of the pulse. However, for the “Comb Pulse”, the reference is the center of the last saturation pulse.

Setting “Comb Mode” to “P1 ALT” alternates the P1 value. In that case, measuring T1 requires two FID/Echo measurement drivers. The “ASW” signal must be used for receiver gating.

Similarly, setting “Comb ALT” alternates between with and without comb pulses.

Pressing “More Settings” opens the following screen.

![](media/image26.png)

For “Phase Cycle Count”: up to 4 are standard cycles for pi/2 and pi pulses; beyond 4, the phase of Comb pulses also changes.

Checking “Conserve St.E. Phase” enables the phase cycle for Stimulated Echo measurement. Set Comb to 2 pulses, set the Comb pulse interval equal to τ, set the pi/2 pulse width to 0, and set the pi pulse width equal to the Comb pulse width.

Setting “Multi-Echo” to 2 or more creates a Carr-Purcell-Meiboom-Gill (CPMG) cycle. CPMG also phase-cycles. Appropriate settings in the FID/Echo measurement driver are also required.

Use “Port Selector” to choose the function of each port. “Gate”: pulse gate. “PreGate”: gate with setup time for power amplifier. “Trig1”: trigger signal rising at 2τ. “Trig2”: trigger signal rising at pi/2 pulse and falling at pi pulse. “ASW”: gate for receiver, goes high during the set period before and after 2τ. “QSW”: Q-switch output, goes high only immediately after pulses. “Pulse1”: pi/2 pulse. “Pulse2”: pi pulse. The QPSK logic is as follows. (Phase) “QPSK-A” “QPSK-B” “QPSK-NonInv” “QPSK-Inv” “QPSK-PS-Gate”: 0°: L L H L L; 90°: H L H L H; 180°: H H L H L; 270°: L H L H H. Incidentally, the western NMR group uses “QPSK-A” and “QPSK-B” logic, while the eastern NMR group uses “QPSK-PS-Gate” and “QPSK-Inv” logic.

## Current-Reversed Resistance Measurement

This is an analysis-only driver that takes the difference of voltage data from a DMM while reversing a DC source.

![](media/image27.png)

Values are sent to Scalar Entry.

Scripting nodes: source drivers `DMM`, `DCSource` (select which instruments to use), `DMMChannel`, `Control` (start/stop the reversing cycle); `Resistance` is the readback (also sent to the Scalar Entry).

Python-based 4-terminal resistance measurement Test4Res (simple) (pydrivers.py)

Python-based 4-terminal resistance measurement Py4Res (multi-current) (pydrivers.py)

## NMR FID/Echo Measurement

This is an analysis-only driver that removes background from DSO data, extracts a window, accumulates, and performs spectral analysis.

![](media/image28.png)

For standard echo observation, set the DSO trigger to 2τ (=“Trig1”) and put the DSO in “Single Sequence” mode.

Starting from “Position from Trigger”, “Width” cuts out the analysis range from DSO data. For “Multi-Echo”, the result is further averaged over “Echo Count” repetitions.

If “Background (BG) Subtraction” “Width” is non-zero, the average level from “BG Measurement Position” to that “Width” from the trigger is subtracted. To avoid degrading S/N, the subtraction “Width” should be much longer (several times or more) than the data “Width”. If “Periodic Noise Removal” is checked, dominant periodic external noise components are also estimated from the BG measurement (least-squares fit) and their extension subtracted. An information criterion algorithm can be selected for whiteness testing. This processing involves many FFTs and requires significant CPU power, but it is worth it. Always use it during frequency sweeps.

Checking “Phase Inversion Cycle” alternates between cases where the echo phase is inverted and non-inverted as seen by the DSO, and takes the difference. Time-dependent background components can be subtracted. For relaxation and spectrum measurements, the result of an even number of averages is passed on.

Checking “Incremental” clears the screen once and continues accumulating until “Erase” is pressed. The accumulation count is displayed. Useful when searching for a signal or taking FT.

Clicking “Spectrum Display” opens the following screen.

![](media/image29.png)

Normally, the result of ZF-FFT (Zero-Filling Fast Fourier Transform) is displayed. Set the FFT time-axis origin relative to the trigger position in “FFT Origin”. A “Window Function” can also be applied to the FFT.

The red portion “abs” is the absolute value of the complex FFT. If the FFT origin is correct, “phase” should be flat. “dark” is the noise level estimated from the background. “Peaks” shows peak values.

The main screen’s “IFFT Re.”/“IFFT Im.” shows the IFFT of the spectral analysis result — i.e., for ZF-FFT, just the windowed waveform. “DSO Re.”/“DSO Im.” shows the background-processed DSO waveform faintly.

The maximum value and its frequency are sent to Scalar Entry.

Scripting nodes: source drivers `Pulser`, `DSO`; analysis window `FromTrig` (“Position from Trigger”), `Width`, `NumEcho` (“Echo Count”), `EchoPeriod`; background `BGPos`, `BGWidth`, `UsePNR` (periodic noise removal); FFT `FFTPos` (“FFT Origin”), `FFTLen`, `WindowFunc`, `WindowLength`; accumulation `ExAvgIncr` (“Incremental”), `ExtraAvg`, `AvgClear` (“Erase”), `PhaseAdv`, `DIFFreq`, `VoltLimit`; `SpectrumShow` opens the spectrum panel.

## NMR Relaxation Rate Measurement

This is an analysis-only driver that measures the relaxation rate from FID/Echo measurement results. It also controls the pulser. Cannot be used when FID/Echo is in incremental averaging mode. Window function settings are not inherited; they can be adjusted while viewing results.

![](media/image30.png)

Checking “Control Pulser” clears the results once, and every time data is recorded, the next P1 etc. value is set on the pulser. For “Random”, the value is determined completely at random. For “Flatten”, unfilled regions are preferentially assigned. Setting “P1 Distribution” to “Log” searches uniformly on a logarithmic scale between “Min” and “Max”. The next scheduled value is shown in “Next” and can be changed as needed.

“Fitting Status” shows the least-squares fit result for the “Relaxation Function”.

Checking “Auto Phase” selects the phase that maximizes the change.

“Smoothing Samples” specifies the number of divisions for grouping nearby horizontal-axis values before fitting. The divisions are logarithmic, which suits a P1 spread over decades. In T2 multi-echo mode they are linear instead, because an echo train is: the echoes sit at 2 tau, 4 tau, … and the count is set from the pulser whenever the number of echoes changes, so each echo becomes one point. Lower it afterwards to reduce the train to fewer points, evenly; it stays as you set it until the echo count changes again. Fewer than about ten samples draws a warning in the other modes.

Checking “Auto Window” selects the window function that maximizes S/N, but turn this OFF if frequency dependence is physically important (e.g., in superconducting states).

<span dir="rtl">Checking “Fit M(infinity)” also makes the t→∞ value a fitting parameter. Turn OFF for standard T2 measurements.</span>

“Frequency” sets the center frequency of the analysis range for the FID/Echo signal. Changing this value clears previous measurement results.

“Fitting Reset” randomly initializes the fitting parameters and restarts the fit when fitting is not working well.

When the pulser is set to “P1 ALT” or “Comb ALT”, two FID/Echo analysis drivers must be set.

Values (1/T1,2,st.e. and errors) are sent to Scalar Entry.

### Density Mapping

Besides the single relaxation rate, the “Density Mapping” tab inverts the same recovery (or decay) curves into a **distribution of relaxation times**, one for every frequency across the FID/Echo spectrum, and shows it as a color map of T against frequency. This is an inverse Laplace transform, which is ill-posed: without help, tiny noise turns into wild oscillations. KAME solves it by Tikhonov regularization under the constraint that the distribution is nowhere negative (a non-negative least-squares fit), which is what a population of relaxation components is; the constraint removes most of the oscillation by itself, so far less smoothing is needed than an unconstrained fit would need, and sharp features survive.

“Band Width” and “Resolution” set the frequency axis of the map, with “Window Func” and “Window Width” applied to each pulse before its Fourier transform.

“Tikhonov Matrix” chooses what the smoothing penalizes: “Identity” the size of the distribution (the plainest choice), “2nd Derivative Op.” its curvature, which favors smooth distributions and, on synthetic data, comes closer to the truth for the same noise.

“Regularization Optimizer” chooses how strongly to smooth, i.e. how the regularization parameter λ is found. “Off” disables the map. “Noise Analysis” raises λ until the misfit equals the noise measured on the dark part of each record (the discrepancy principle). “L Curve” and “GCV” need no noise estimate: the former takes the corner of the misfit-versus-roughness curve, the latter minimizes the generalized cross-validation score. All three are evaluated on the reference row and then applied to every row. “AllNonNegative” is the discrepancy principle evaluated on the constrained fit itself.

Each bin is weighted by its own noise — a bin averaged over more records counts for more — and what stands below twice its propagated noise is not drawn, so the speckle of a sparse solution does not read as peaks.

“Unconstrained” shows the linear (unconstrained) inversion with the same λ instead, for diagnosis only: its negative lobes point at a phase or baseline problem in the data, and a peak that is broader there than in the constrained map is one that λ, not the data, has widened.

The line on the density map records what it took to make it: the criterion and matrix, `nnls` or `linear`, `lam` (λ), `w` when the bins are weighted, `rms/sig` (the misfit of the reference row against its noise — about 1 is a fit, well above is over-smoothed, well below is noise being fitted), `sd/pk` (the noise floor of the picture against its peak), `lin-neg` (how far the unconstrained solution goes negative, against its peak — well below zero says look at the phase or the baseline), the T range and grid, the number of bins and the relaxation function.

Scripting nodes: source drivers `Pulser`, `NMRPulseAnalyzer1`, `NMRPulseAnalyzer2` (the second is for P1/Comb ALT); `Active` (“Control Pulser”), `P1Min`, `P1Max`, `P1Next` (“Next”), `P1Strategy` (Random/Flatten), `P1Dist` (“P1 Distribution”, Log/…), `RelaxFunc` (“Relaxation Function”), `Mode`, `Freq` (analysis center frequency), `Phase`, `AutoPhase`, `AutoWindow`, `WindowFunc`, `WindowWidth`, `MInftyFit` (“Fit M(infinity)”), `AbsFit`, `SmoothSamples`, `ResetFit` (“Fitting Reset”), `ClearAll`, `FitStatus`. Density mapping: `MapMode` (“Regularization Optimizer”), `MapTikhonovMatrix`, `MapUnconstrained`, `MapBandWidth`, `MapFreqRes` (“Resolution”), `MapWindowFunc`, `MapWindowWidth`.

## NMR Frequency Sweep Measurement

This is an analysis-only driver that measures a frequency sweep spectrum from FID/Echo measurement results. It also controls the SG. Cannot be used when FID/Echo is in incremental averaging mode. Window function settings are not inherited; they can be adjusted while viewing results.

Performs the so-called Fourier Step Sum (FSS), accumulating ZF-FFT results while shifting. However, by converting back to the time domain, post-processing window function selection is enabled.

![](media/image31.png)

Checking “Start Sweep” clears the results and changes the SG frequency in “Step” increments from “Center Frequency” − “Span”/2.

“Auto Phase” selects the phase that maximizes the real part, but phase is typically meaningless in frequency sweeps.

The FSS “Band Width” can be specified numerically before measurement begins, or selected from 3 options during post-processing: “50%”, “100%”, “200%”.

“LC Tuning” selects how to tune the circuit during sweeps. “As is” does nothing. “Auto Tune” uses the auto-tuner driver to tune at each “Step”. “Await” turns off the pulse at each “Step” and waits for the user to turn the pulse back on.

### Relax. Map

When the pulser emits an echo train (CPMG), the “Relax. Map” tab inverts the decay of the echoes at every frequency of the swept spectrum into a distribution of T2 against frequency. The inversion is the one described under the relaxation rate driver's “Density Mapping” — the same regularization, criteria, weighting, noise mask, “Unconstrained” view and status line — applied to a decay rather than a recovery, with no fit feeding it.

“Echoes/Bin” sums consecutive echoes into one time bin, trading time resolution for S/N and a smaller problem; a bin's kernel row is the mean over its echoes, so no time is misattributed. “Res. [kHz]” sets the frequency resolution of the map, and “T ext [dec]” extends the T grid beyond the measured time window by that many decades, so components slower than the train can be seen at its edge instead of distorting the rest. “Phase” chooses how the complex signal becomes the real curve that is inverted, “Window” and “Width [%]” the window applied per echo.

Scripting nodes: source drivers `PulseAnalyzer`, `SG1`, `Pulser`, `AutoTuner`/`AutoTunerSecondary`; `Active` (“Start Sweep”), `CenterFreq`, `FreqSpan` (“Span”), `FreqStep` (“Step”), `SG1FreqOffset`, `TuneCycleStep`/`TuneCycleStrategy` (the “LC Tuning” behavior); FSS/FFT shared nodes `BandWidth` (with `BandWidthList`), `AutoPhase`, `Phase`, `WindowFunc`, `WindowWidth`, `SpectrumSolver`, `Clear`. Relax. Map: `MapMode` (“Regularization”), `MapTikhonovMatrix` (“Matrix”), `MapUnconstrained`, `MapEchoesPerBin`, `MapFreqRes`, `MapPhase`, `MapTExtDecades`, `MapWindowFunc`, `MapWindowWidth`.

## NMR Field Sweep Measurement

This is an analysis-only driver that measures a field sweep spectrum from FID/Echo measurement results. The field value is read from the magnet power supply driver or a DMM. Cannot be used when FID/Echo is in incremental averaging mode. Window function settings are not inherited; they can be adjusted while viewing results.

Performs the Fourier Step Sum (FSS) by accumulating ZF-FFT results while shifting. However, by converting back to the time domain, post-processing window function selection is enabled.

![](media/image32.png)

See also the frequency sweep section for explanation of settings.

Internally, during FSS, the frequency origin is set to −log(H) × “Center Freq”. This allows correct accumulation even when shifting the field for pure NMR. Effective when the resonance frequency is proportional to the field, or when “Center Freq” \>\> 0.001 × “Band Width”.

The field value used is the read value multiplied by “Field Factor”, plus the “Residual Field” value.

Field control must be done by a separate driver or manually.

<span dir="rtl">“Resolution (Approx.)” specifies the horizontal axis precision, but changing this during measurement may clear the results.</span>

Scripting nodes: source drivers `PulseAnalyzer`, `MagnetPS` (the field source — may be a magnet PS, a DMM, or a QD PPMS); `CenterFreq`, `Resolution` (“Resolution (Approx.)”), `FieldMin`, `FieldMax`, `FieldFactor`, `ResidualField`; plus the FSS/FFT shared nodes `BandWidth`, `AutoPhase`, `Phase`, `WindowFunc`, `WindowWidth`, `SpectrumSolver`, `Clear`. Field control itself must be driven separately.

## NMR Auto LC Tuner

This is an analysis-only driver that adjusts an LC resonant circuit while monitoring a vector network analyzer. It performs fitting assuming a series LCR resonant circuit, estimating capacitor displacement and backlash while tuning. While it tunes it switches external RF relays to the network analyzer, either by bit 0 of a motor driver's “AUX” output or by channel 1 of a relay driver.  
![](media/image2_t.png)

Scripting nodes: source drivers `NetworkAnalyzer` (the VNA it watches), `STM1`/`STM2` (the stepper-motor drivers for the two tuning capacitors), and optional `RelayDriver` (an STM, whose AUX bit 0, or a relay driver, whose channel 1, switches the RF relays to the VNA during a tune); `Target` (target frequency), `ReflectionTargeted`/`ReflectionRequired` (tuning goals), `UseSTM1`/`UseSTM2` (which axes to drive), `FitFunc`, `SearchMode` (0: Newton, 1: Alternate STMs, 2: Servo); status readbacks `Tuning` (true while a tune is in progress), `Succeeded`, `FitStatus`, and the fitted circuit values `L1`, `R1`, `R2`, `C1`, `C2`; `AbortTuning` (touchable) stops a tune. Preset-angle helpers: `AddPresetAngles`, `TrustPresetAnglesInPercent`, `DescPresetAngles`.

“Search” chooses how the two STMs are moved. **Newton** moves both at once towards the capacitances the fitted circuit predicts, measuring both STMs before every step by test rotations there and back, which backlash spoils. **Alternate STMs** tunes as one does by hand: one STM at a time, the one the resonant frequency is relatively more sensitive to setting the frequency, the other the match. **Servo** moves both STMs at once to the match the fitted circuit predicts. Alternate and Servo read the fitted capacitances as the capacitors' own positions. They never read an STM's gain off a move without allowing for the gear's play, which they learn from what did not arrive, and their test rotations go one way only, with no return leg. In simulation (Q 50–1000, play up to 60 deg., cross-coupled and curved capacitors; 384 cases on each of two grids, the second with other gear ratios and more fit noise) neither ever failed to reach −20 dB, taking about 5 (Servo) and 6 (Alternate) moves on average, against about 15 for Newton, which failed in 1 case on the first grid and in 61 on the second. With one STM all three are the same search.

To tune from a script: select `NetworkAnalyzer` and the `STM1`/`STM2` motor drivers, enable `UseSTM1`/`UseSTM2`, then **set `Target` — writing the target frequency starts the tune** (it activates the motors and sets `Tuning` true). Poll `Tuning` until false, then read `Succeeded` (and `FitStatus`) for the outcome; call `AbortTuning` to give up. The tuner drives the motors itself, so do not also command `STM1`/`STM2` `Target` while a tune is running.

# Script Control

Control via Python (+ IPython)/Ruby is possible. Inside KAME, dedicated Python/Ruby threads run continuously; a monitor program (kame/script/pythonsupport.py, rubysupport.rb) creates new Python/Ruby threads to load and execute scripts (.py, .seq).

Standard input and output are redirected and displayed in the center of KAME. Character encoding is UTF-8.

If an error occurs, the backtrace is displayed in red.

The numpy as np / Math modules are pre-loaded.

Communication and control with KAME is done via XNode class objects. These objects are organized in a tree structure, with the Measurement object as the root.

Hovering the mouse pointer over a control target shows the Python/Ruby object name, method list, and current value in the “Node Browser” tab.

Python supports nearly the same features as C++; refer to modules/python/pydrivers.py. help(hogehoge), inspect.getmembers(hogehoge), and Jupyter’s tab completion are also useful.

### Control from Python

To access KAME’s node tree from Python, start from the Root() object. Use Snapshot to read values and Transaction to write values.

```python
root = Root()  # root of the node tree

# Read a value (Snapshot)
shot = Snapshot(root)
print(shot[root])  # payload of the root node

# Access child nodes
tempcontrol = root["tempcontrol"]
print(float(tempcontrol["temp"]))  # XDoubleNode can be converted to float

# Write a value (Transaction)
for tr in Transaction(tempcontrol["setpoint"]):
    tr[tempcontrol["setpoint"]] = 4.2  # Auto-retry on conflict
```

To write a driver in Python, subclass XPythonDriver\<T\> and register it with exportClass(), then it will be instantiated by the framework in the same way as compiled drivers.

```python
class MyDriver(kame.XPythonCharDeviceDriverWithThread):
    def analyzeRaw(self, reader, payload):
        payload.local()["value"] = float(reader.pop_string())
    def visualize(self, shot):
        ...

MyDriver.exportClass("MyDriver", MyDriver, "My Instrument")
```

KAME has an embedded IPython kernel; when IPython is available, a Jupyter client can be connected to the running process for interactive operation and live plotting. Launch via “Script → Launch Jupyter notebook” in the menu.

The following is about Ruby.

The XNode class supports methods similar to Array.

For example, Measurement\["Drivers"\]\["NMRT1"\]\["P1Min"\] accesses the control target object (in this case, an XDoubleNode class).

The XValueNode class and its subclasses support assignment via the value= method and value retrieval via the value method.

Ruby control has a slight time lag, so when assigning values consecutively, include appropriate sleep intervals.

### Ruby Example (Saving spectra at each temperature)

```ruby
def wait_within(node, val, min_wait, timeout, incr = 1)
  tstart = Time.now
  print "Wait for stabilize '#{node.name}' within #{val}"
  sleep min_wait
  while tstart + timeout > Time.now
    if node.get().abs <= val then
      print "OK. #{Time.now - tstart} sec. lost"
      return true
    sleep incr
  end
  print "Time out #{Time.now - tstart} sec."
  false
end

tempctl = Measurement["Drivers"]["TempControl2"]
pulser = Measurement["Drivers"]["Pulser"]
pulse = Measurement["Drivers"]["NMREcho"]

for temp,rept in [[10,100],[20,50],[40,25]]
  print "T=#{temp}K\n"
  pulser["RT"].value= rept
  pulser["Output"].value= true
  tempctl["TargetTemp"].value=temp

  pulse["ExAvgIncr"].value= false
  sleep(3)
  pulse["ExAvgIncr"].value= true
  pulse["Spectrum"]["FileName"].set("hogehoge-#{temp}K-ft.dat")
  slp = [300.0, rept*100/1000.0].max()
  sleep(slp)
  pulse["Spectrum"]["Dump"].touch()

  wait_within(tempctl["Stabilized"], temp/100.0,30,36000)
end
```
end

# Software Transactional Memory (STM)

KAME’s core data model is a lock-free, snapshot-based STM (Software Transactional Memory). All instrument data is stored in a tree of Node\<XN\> objects; reads and writes are done via snapshots and transactions rather than locks.

Reading (O(1) snapshot):

```cpp
Snapshot<NodeA> shot(node); // Atomic load, no lock needed
double x = shot[node].m_x;
```

Writing (optimistic transaction, auto-retry):

```cpp
node.iterate_commit([](Transaction<NodeA> &tr) {
    tr[node].m_x += 1; // Copy-on-write on first access
}); // Auto-retry on conflict
```

This STM operates without deadlocks in a multi-threaded environment; the UI thread never blocks hardware I/O. Python and Ruby scripts also access the node tree through the same transaction API.

#### Node Tree Structure

Instrument data is stored in a tree of Node\<XN\> objects:

```
Node<XN>
 └─ Linkage ──atomic_shared_ptr──▶ PacketWrapper
     └─ Packet
         ├─ Payload (user data)
         └─ PacketList (child packets)
```

#### Commit Mechanism

1. A Transaction saves m_oldpacket at construction time.

2. operator\[\] clones the payload on first write (copy-on-write) and assigns a unique serial number.

3. commit() performs a single CAS operation on the Linkage; if packet ≠ m_oldpacket, it detects a conflict and retries.

4. Event notifications to listeners are only sent after a successful commit (intermediate states are invisible externally).

Multi-node consistency is guaranteed by the “bundling” protocol. The parent packet absorbs child packets with a multi-phase CAS protocol, making the entire subtree consistent under a single atomic pointer. The m_missing flag marks stale child packets and triggers re-bundling as needed.

Collision backoff: Linkage::negotiate() uses the m_transaction_started_time timestamp to impose proportional waits on conflict detection, preventing livelock.

iterate_commit_while(lambda) can abort the retry loop by returning false from the lambda, useful for conditional transactions.

#### Lock-Free atomic_shared_ptr

The O(1) snapshot reads and CAS-based commits above require a shared pointer that is itself lock-free. atomic_shared_ptr (in kamepoolalloc/atomic_smart_ptr.h, introduced in January 2006 as part of the 2.0-beta3 rewrite) provides this. It is a custom implementation of what C++20 calls std::atomic\<shared_ptr\>.

The core technique embeds a small local reference counter in the low bits of the pointer to the reference-control block — bits guaranteed zero by allocator alignment. reserve_scan\_() atomically increments this local counter via CAS to "pin" the pointer for reading; leave_scan\_() decrements it. Between these two calls, even if another thread swaps the pointer, the object cannot be freed because the local count is non-zero. A separate global reference counter in the control block tracks long-lived ownership. Setters transfer any outstanding local count to the global counter before swapping, so leave_scan\_() can fall back to decrementing the global counter if the pointer changed.

For types that inherit atomic_countable (notably Payload), the global reference counter is stored inside the object itself (intrusive counting), eliminating a separate heap allocation per shared-pointer instance.

Comparison with standard-library implementations (as of late 2024): libstdc++ (GCC) uses a spinlock, vulnerable to priority inversion. MSVC uses a lock bit + WaitOnAddress, blocking under contention. libc++ (Clang) has not yet implemented it. KAME’s implementation (2006–) uses tagged-pointer CAS and is truly lock-free.

\[Note\] Taking a nested Snapshot inside a transaction in a tree with hard links (children with two parents) may break consistency. Use tr\[\*node\] instead of a nested Snapshot in such cases.

*(The following was written by Claude based on source code analysis.)*

#### Comparison with Other STM Designs

Common STMs (Haskell TVar, Clojure dosync, ScalaSTM) are “flat”, operating on a set of independent transactional variables. KAME’s STM is “tree-structured”: the entire instrument node tree is shared state, and snapshots are always consistent at the subtree level.

Key design differences:

Conflict granularity: flat STM = per-variable / KAME = per-packet (subtree root)

Read model: flat STM = readTVar/deref / KAME = Snapshot (outer) or tr\[\*node\] (inner)

Consistency scope: flat STM = explicitly specified variables / KAME = entire subtree via bundling

Commit log: flat STM = redo log or write set / KAME = copy-on-write + single CAS

Retry: flat STM = retry/orElse / KAME = iterate_commit/iterate_commit_while

Blocking: flat STM = aborts on read-set change / KAME = none (timestamp backoff)

Memory management: flat STM = GC / KAME = lock-free atomic_shared_ptr (reference counting)

Comparison with Intel TSX/RTM (hardware transactional memory): HTM aborts on cache-line conflicts even for logically independent operations, and has strict capacity limits. KAME’s STM only aborts on packet identity changes (semantic conflicts), tolerates large read sets, and degrades via software backoff rather than falling back to a global lock.

Comparison with TinySTM/NOrec (C library STMs): These use a global version clock, per-object version stamps, and per-transaction read/write logs. KAME has no read log; Snapshots are merely immutable pointers, so reads outside transactions have truly zero overhead. Instead, the write path clones the payload in advance.

Why KAME’s STM is effective for laboratory software:

① No deadlocks: locks are never held across hardware I/O or UI redraws. Slow UI threads never block fast data acquisition threads.

② Multi-instrument consistency: a Snapshot of any subtree is always internally consistent. Even when multiple drivers update simultaneously, the data seen by the UI is always in a coherent state.

③ Safe access from Python/Ruby scripts: scripts manipulate the node tree via the same transaction API as C++, so scripts never corrupt instrument state regardless of execution timing.

# AI-Assisted Experiment Automation (MCP)

> **This chapter is maintained in `doc/manual/kame-9-en.md`, not in the `.docx`.**
> It changes far more often than the rest of the manual, and it is also the
> version AI assistants read (the `kame_manual` tool serves this file). Do not
> overwrite it from a docx conversion; regenerate the docx from here instead.

KAME includes a built-in [Model Context Protocol](https://modelcontextprotocol.io/)
(MCP) server. MCP is an open protocol that gives AI assistants a standard way
to use external tools. KAME's server connects to its embedded IPython kernel,
so an assistant can run Python inside KAME with the same environment a Jupyter
notebook has: `Root()`, `Snapshot()`, `Transaction()` and every loaded driver.

The assistant is also given KAME's instrument-safety rules by the server
itself, so they apply in every client: motion may be irreversible, warming a
cryostat above room temperature needs your confirmation, RF output has limits,
and camera images must be read through 2-D math tools rather than off the
display bitmap. Removing a client-specific skill or prompt never removes these.

## Available Tools

| Tool | Description |
|------|-------------|
| `kame_api` | Retrieve the Python API quick reference (for AI orientation) |
| `kame_manual` | Retrieve this manual — table of contents or a specific section |
| `execute_code` | Execute Python in KAME's interpreter; returns text and matplotlib plots. ~30 s limit |
| `execute_code_async` | Run long experiments in a background thread; returns a job id |
| `get_result` | Check the status/progress of an asynchronous job |
| `stop_job` | Request a cooperative stop of a running asynchronous job |
| `tree` | Browse the node tree (names, types, values) to a given depth |
| `kame_status` | Check KAME status and list active drivers |
| `notebook_status` | Open notebooks, kernel busy/idle, currently executing cell |
| `notebook_read` | Read notebook cells with indices |
| `notebook_edit` | Replace/insert/delete a cell on disk (reload the browser tab afterwards) |

## Usage Examples

Instruct the assistant in natural language:

- "Read the current temperature from LakeShore1"

- "Sweep the magnetic field from 0 to 5 T in 0.1 T steps, recording NMR signal at each point"

- "Plot the last 100 DMM readings"

## Setup

1. Install the server's requirements:

   ```
   pip install mcp jupyter_client
   ```

   Either mcp 1.x or 2.x will do from 8.6.1 on — 2.0 renamed the server class
   and moved its module, and the server takes whichever it finds. **On 8.6 and
   earlier, install `"mcp<2"` instead**: those builds import
   `mcp.server.fastmcp`, which mcp 2.x removed, so a plain `pip install mcp`
   gives them a package that imports yet cannot start the server — the symptom
   is a `ModuleNotFoundError` on that submodule, not a missing `mcp`.

   This need not be the Python embedded in KAME. The MCP server is a separate
   process, and KAME looks for an interpreter that can import both packages:
   Jupyter's own, then a folder named `kame-mcp-venv` beside the installation,
   then the venv the Pydantic AI links use (which already has `mcp`: the one
   you picked, or the `.venv` that `uv sync` made beside the agent you chose),
   then `python3` and versioned `python3.X` names. Creating `kame-mcp-venv` is
   the recommended way to keep these packages away from your system Python.

   **On Windows it is the only way.** None of the interpreters KAME can
   otherwise reach will do: the bundled `resources\python3.x` has no `pip`,
   MSYS2's Python is externally managed with no `pip` module (and `mcp` is not
   in `pacman`), and `python3` on `PATH` is usually the Microsoft Store stub.
   Make the venv from a real CPython ≥ 3.10 — [`uv`](https://docs.astral.sh/uv/)
   is the least intrusive way — next to `kame.exe`:

   ```
   uv venv --python 3.12 kame-mcp-venv
   uv pip install --python kame-mcp-venv\Scripts\python.exe mcp jupyter_client
   ```

   KAME searches upward from its `resources` folder, so the venv may also sit
   one level above the unzipped folder. Throughout this chapter `~` is your
   home directory — `C:\Users\<you>` on Windows — and a virtualenv's
   interpreter is `<venv>\Scripts\python.exe` where the text says
   `<venv>/bin/python`.

2. Start KAME and click **▶ Jupyter notebook** in the Script pane (or
   Script → Launch Jupyter Notebook). This starts the notebook *and* the MCP
   server, and writes the connection details that clients need.

3. Launch a client from the Script pane, or register one permanently (below).

## Launching a client

The Script pane offers one-click launches, each already pointed at this KAME:

| Link | Starts |
|------|--------|
| **Claude: Code / app** | Claude Code in a terminal, with KAME's plugin loaded automatically (macOS and Linux; on Windows the server is still passed, through the workspace `.mcp.json`, but not the skill) / the Claude desktop app |
| **Codex: CLI / fugu / app** | Codex in a terminal. The server is passed for that session only — nothing is written to your Codex configuration |
| **Pydantic AI: CLI / web** | The `clai` command from your virtualenv, given KAME's agent. **web** also opens your browser once the server answers |
| **Pydantic AI: ⚙ settings** | Creates `~/.kame_pyai.env` from a commented template on first use and opens it in your editor (Notepad on Windows): the model and the API key go there, one line each |
| **Pydantic AI: ⚙ agent** | Use an agent module of your own instead of KAME's (see below) |

On first use of a Pydantic AI link, KAME asks for the virtualenv that has
`pydantic-ai` installed and remembers it. The project folder is fine: KAME
looks inside it for `.venv`, `venv` or `env`, and accepts `bin/python` or
`Scripts\python.exe`. On Windows this virtualenv must again be a real CPython
(see the note under Setup), and it needs `clai` and `uvicorn` beside
`pydantic-ai` for the **web** link.

One thing is needed before the first chat: an API key, in the file that
**⚙ settings** opens — fill in a `..._API_KEY=` line, save, and click **CLI**
or **web**. KAME's agent then asks that provider which models it serves and
offers them: OpenAI's two newest `gpt-N` families, every `fugu` Sakana lists,
Anthropic's newest Opus, Fable and Sonnet, Google's two newest Gemini versions
(`GOOGLE_API_KEY`), or everything a local server (Bionic,
Ollama) has loaded. The first is the default. A `KAME_PYAI_MODEL=` line
puts the models it names (several, comma-separated) at the top of the menu,
the first of them becoming the default; the rest of the menu stays, local
models included. A Claude model may write 32000 tokens per reply, thinking
included; other providers keep their own limit. `KAME_PYAI_MAX_TOKENS=` in
the same file sets one limit for every model. Nothing has to be exported in a shell profile:
neither pydantic-ai nor `clai` reads a `.env` by itself, and a GUI application
does not see shell exports anyway, so KAME's agent reads this file (and a
`.env` in the notebook workspace) on every launch. A key that *is* in the
environment takes precedence over the file.

## Registering a client permanently

A client you did not launch from KAME has no way to be told where the server
is, so it needs an entry of its own. **▶ Register KAME with your AI clients**
writes one into whichever clients are installed. The first click only reports
what would change — every path, and the old and new entry for any file that is
edited — and a second click applies it.

| Client | How it is registered |
|--------|----------------------|
| Codex | `codex mcp add` |
| Antigravity CLI (`agy`) | `agy mcp add` |
| Claude Desktop | its `claude_desktop_config.json`, edited additively after a backup |
| LM Studio / Bionic | nothing to do — open the notebook workspace as a project and it reads the `.mcp.json` KAME writes there |

The entry runs a launcher that finds the current kernel by itself, so it stays
valid across KAME restarts and does nothing while KAME is closed (its tools
simply report that KAME is not running). On Windows the entry is the batch
twin, `plugin\bin\kame-mcp-server.cmd`, run through `cmd /c`, since no client
starts a `.cmd` directly; it is written to mirror the POSIX launcher but has
had less use.

## Using your own Pydantic AI agent

KAME ships a ready-made agent, but it owns only the connection to KAME — not
your choice of model, capabilities or instructions. An agent that should also
have, say, a code-reading capability, memory that survives runs, or a list of
models to switch between belongs in a module of your own; it needs KAME's
toolset added to it as one capability.

**⚙ agent** picks that module. KAME checks the file really exposes a
`pydantic_ai.Agent`, notes which variable holds it, and runs it from its own
directory. If the module also builds a web app with `Agent.to_web(models=…)`,
the **web** link serves that app, so the model list in the browser is the one
you declared. Cancel in the dialog returns to the agent KAME ships.

Nothing about KAME needs to be hard-coded in such a module: KAME puts the
`kame_pydantic_ai` module on `PYTHONPATH` when it launches yours, and that
module knows where the running KAME is (from `~/.kame_mcp_url`, rewritten at
every notebook launch) and has already loaded `~/.kame_pyai.env` into the
environment by the time yours imports it:

```python
from pydantic_ai import Agent
from kame_pydantic_ai import kame_mcp        # KAME's MCP server, as a capability

agent = Agent('anthropic:claude-opus-5-5',
              capabilities=[kame_mcp()],      # plus Coder(), Memory(), WebSearch()...
              instructions='...')
```

`kame_toolset()` is the same server as a toolset (`toolsets=[...]`) for older
pydantic-ai APIs, and `kame_settings()` returns what the settings file held,
for anything that wants the keys without `python-dotenv`. `kame_usage_logging()`
returns the per-request usage recorder as capabilities
(`capabilities=[..., *kame_usage_logging('my-agent')]`), so your agent's calls
land in the same
`usage.jsonl` as KAME's. `kame_notebook_files()` gives the model three tools
for the folder the notebook serves — list it, read a text file, write one —
which KAME's agent has too: they work in that folder and its subfolders (a
symbolic link out of it included), and are off altogether when the notebook
folder is your home directory or above it, which would hand the model
`~/.kame_pyai.env` with your keys, `~/.ssh` and the rest; open the notebook in a
folder of its own to use them. They never touch a name starting with `.` or a
key file, replace an existing file only when told to, and leave notebooks to
`notebook_edit`. There is no delete. `kame_web_plots(app)` and `FIGURE_INSTRUCTIONS` are
described under *What each client can show you*. `kame_mcp()` speaks
HTTP to the running KAME, so the virtualenv needs neither `jupyter_client`
nor the stdio launcher, and a path such as
`.../kame.app/Contents/Resources/plugin/bin/kame-mcp-server` (or
`...\resources\plugin\bin\kame-mcp-server.cmd`) — which exists on one
machine only — has no place in the module. To run the same module outside KAME (`clai web -a app:agent`
from a shell), add KAME's `Resources` directory to `PYTHONPATH`, or copy
`kame_pydantic_ai.py` next to it.

**Local models (Bionic, LM Studio, Ollama, llama.cpp).** Any OpenAI-compatible
server works, and Bionic has two roles here: as an MCP *client* it opens the
notebook workspace as a project and needs nothing (above); as a model
*server* it feeds Pydantic AI. For the latter, download a chat model in
Bionic and start its local server (Developer tab → Start Server, or
`lms server start`). KAME asks Bionic which port its server is on, so a port
changed in Bionic's settings (1234 is the default) needs no setting in KAME;
`KAME_PYAI_BIONIC_URL` in the settings file overrides it. Bionic's models are
listed only while that server runs, and Bionic starts it only when asked: its
server settings can start it whenever Bionic launches, and KAME's agent says
so in its window when Bionic is installed but not serving. A running server's chat
models are all in the web UI's menu, next to the cloud models; Bionic loads
the one you pick on first use, which takes a while for a large model. KAME's
agent sends some 7k tokens (its instructions and tool list) before your first
word, so if the first message fails on the context length, raise that model's
context length in Bionic. To make one of its models the default, one line in
the settings file, with the model id as `lms ls` prints it:

```
KAME_PYAI_MODEL=bionic:qwen/qwen3.8-27b
```

`ollama:<id>` is the same for Ollama (port 11434), and `local:<id>` with
`KAME_PYAI_LOCAL_URL=http://…/v1` for any other server. These prefixes carry
the server's address themselves, so they coexist with `OPENAI_API_KEY` in the
same file — do not point `OPENAI_BASE_URL` at a local server, which would
redirect the OpenAI key there. No key is needed. The model must support tool
calls (Qwen3, Llama 3.1 and later, Mistral, GPT-OSS do), since everything
KAME offers arrives as tools; a model without them will chat but never touch
an instrument.

Which model is used:

- Your own agent uses the model bound in your module. KAME does not override it.
- KAME's agent binds the first model named in `KAME_PYAI_MODEL` — from the
  environment, the workspace `.env`, or `~/.kame_pyai.env`, in that order. Several
  may be listed, separated by commas; they populate the web UI's model menu.
  With none set, the menu is what the present keys reach (`kame_models()`,
  asked of each provider at start-up) and its first entry is bound; only the
  `clai` fallback path (no `uvicorn`) still applies clai's own default,
  `openai:gpt-5`, when nothing is named.
- Your own module gets the same menu from `kame_models()` —
  `Agent.to_web(models=kame_models())` — so a model published after the file
  was written appears without an edit.
- `sakana:<model>` (`fugu`, `fugu-ultra-v2.0`, …) reaches Sakana AI with
  `SAKANA_API_KEY`. pydantic-ai has no Sakana provider, so KAME's agent resolves
  the prefix itself; that makes it the bound model in the web UI rather than a
  menu entry, and it cannot be given to `clai -m` directly.

## What each client can show you

Every client receives the same tools and the same data, including plots — the
assistant can analyse a figure in all of them. What differs is what *you* see:

- Claude Code, Claude Desktop and Antigravity display plots returned by
  `execute_code`.
- The Pydantic AI web chat UI does not: it renders images the model generates,
  not images a tool returns.

The way around that: every figure `execute_code` returns is **also saved** as
a PNG under `~/.kame_mcp_log/plots/` (the newest 200 are kept), the tool
output names the file right after the image, and the web UI KAME launches
serves that directory at `/plots`, so the assistant's `![figure](/plots/<name>.png)`
renders inline (the UI accepts any image URL; a relative one is same-origin,
so the port does not matter). This needs `uvicorn` in the virtualenv — KAME
then serves the agent's own web app (`kame_pydantic_ai:app`) instead of
`clai web`, whose app nothing can mount on; without uvicorn the **web** link
still works but shows no figures, and says so. An agent module of your own
gets the same by wrapping its app in `kame_web_plots(app)` and appending
`FIGURE_INSTRUCTIONS` to its instructions.

The other route is a **notebook cell**: ask the assistant to put the plotting
code there. It renders inline and stays in the notebook as part of the
measurement record. Reload the notebook tab and run the new cell — appending a
cell is a file edit, so it is not executed for you.

## Long measurements

Anything that loops, sleeps or samples over time should run through
`execute_code_async`, which returns a job id immediately and leaves KAME
responsive. Ask the assistant to report progress at every iteration; that is
also the only point at which a stop request can take effect.

Progress and state are written to `~/.kame_mcp_log/jobs/<job_id>.json` as the
job runs, and a stop request is honoured through a file beside it. That is
deliberate: it means a job can still be inspected and stopped even when the
kernel is too busy to answer.

## Usage records

KAME appends one line per tool call to `~/.kame_mcp_log/`, and the Pydantic AI
client appends one line per model request beside it: calls, tokens and
inference time — never the text of a prompt or a reply. The first is a record
of what an assistant actually did, useful when reconstructing a Methods
section; the second gives cost and local-inference figures that providers do
not always report. Each line of the first names the client that made the
call, by the name and version it gave when it connected (KAME's own agent
says `pydantic-ai`), so the work of several assistants sharing one KAME can
be told apart; KAME's own agent also sends, with each call, the model and
the run behind it, so its lines say which model ran that code. Set
`KAME_MCP_NO_LOG` to switch the tool log off,
`KAME_USAGE_NO_LOG` for the model log.

## Troubleshooting

Most failures here are environmental rather than KAME's, and they are not
guessable from the message. This table is symptom-first.

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: mcp.server.fastmcp` | `pip install mcp` installed 2.x, on a build that only reads 1.x | Use 8.6.1 or later, which takes either; on 8.6 and earlier, `pip install "mcp<2"` |
| `can't open file ...\Resources\kame_mcp_server.py` (Windows) | The 8.5 and earlier Windows binaries could ship without it: nothing deployed the script files, and the packaging step copied whatever the build tree happened to hold | Use 8.6 or later. On an older one, copy `kame/script/kame_mcp_server.py` (and `kame/script/notebook/*.py`) from the source archive into `resources\` |
| `No module named '_socket'`, or exit code 103 | KAME was started from `kame-msyspython.bat`, whose `PYTHONHOME` a real CPython cannot use | Fixed in current builds; otherwise start KAME with `kame.bat` |
| Clicking the Claude or Codex **app** link does nothing (Windows) | Those apps are MSIX packages, not on `PATH` | Fixed in current builds |
| `No interpreter inside <folder>` | uv, poetry and pdm keep the interpreter in a hidden `.venv` | Pick the project folder; KAME looks inside it |
| `PermissionError: [Errno 1] Operation not permitted` | macOS privacy protection. The path is under Documents, Desktop, Downloads or iCloud Drive | Put the virtualenv and project outside those folders, or grant Terminal access to them in System Settings → Privacy & Security |
| `KeyError` on an API-key variable | A `.env` file is not read by anything automatically | Call `load_dotenv()` in your module, or export the variable |
| `Set the XXX_API_KEY environment variable` | The key is neither in `~/.kame_pyai.env` nor in the environment of the terminal window KAME opened (that window runs your login shell — a fresh `cmd` on Windows; KAME's own environment is not inherited, being a GUI process) | **⚙ settings**, add the line `XXX_API_KEY=…`, save, click again. `OPENAI_API_KEY` demanded although you never chose OpenAI: no model was named, so `clai`'s default `openai:gpt-5` applied — add a `KAME_PYAI_MODEL=` line |
| `No model given` | The fallback script (no `clai` in the venv) binds no model itself | **⚙ settings** and uncomment a `KAME_PYAI_MODEL=provider:name` line, e.g. `anthropic:claude-opus-5-5`; a local model is `bionic:<name>` or `ollama:<name>` (see *Local models* above) |
| Your own agent module fails on another machine | It hard-codes a path to KAME or to its stdio launcher, or reads a `.env` that is not there | Replace the MCP line with `kame_mcp()` from `kame_pydantic_ai` (see above); keep keys in `~/.kame_pyai.env`, which that import loads |
| `` `clai` not found in <venv>/bin `` (`<venv>\Scripts` on Windows) — or the **web** link refuses | KAME looks for `clai` next to the interpreter it was given, not on `PATH`; that venv has `pydantic-ai` but not `clai` | `uv pip install --python <venv>/bin/python clai` (`<venv>\Scripts\python.exe`; or `uv sync` in a uv project whose pyproject lists it). A uv venv has no `pip` inside, so `python -m pip` fails there. The **CLI** link works without `clai` |
| `This interpreter has no pydantic_ai` / `<venv> lacks pydantic_ai` | The remembered or picked interpreter is the wrong one, or the package was never installed there | The message prints the install line for that exact interpreter; or delete `~/.kame_pyai_python` (`rm`, or `del` on Windows) and click the link again to pick another venv |
| `No Python with pydantic_ai found` | None of the searched places (`KAME_PYAI_PYTHON`, the remembered one, `$VIRTUAL_ENV`, `<workspace>/.venv`, `python3` on `PATH`, versioned `python3.N`) has it | The message lists a two-line recipe for your OS: `uv venv ~/kame-pyai && uv pip install --python ~/kame-pyai/bin/python pydantic-ai clai uvicorn` (Windows: `%USERPROFILE%\kame-pyai` and `...\Scripts\python.exe`), then pick that folder |
| `Could not reach KAME's MCP server` / `failed to connect` / `MCP server address is not known` | The server runs inside KAME's Jupyter kernel and `~/.kame_mcp_url` is rewritten at each notebook launch and removed on exit — KAME was closed or restarted without the notebook | Start KAME, click **Jupyter notebook** in the Script pane, then the Pydantic AI link. `python kame_pydantic_ai.py --check` verifies the connection without a model |
| Plots do not appear in the web UI; `/plots/…` is Not Found | The UI is `clai web`'s own app, which serves no files: the venv has no `uvicorn`, or the browser tab belongs to a web server started before this KAME (each launch picks a new port) | `uv pip install --python <venv>/bin/python uvicorn` (`<venv>\Scripts\python.exe` on Windows), then click **web** again and use the tab it opens. Your own module: `kame_web_plots(app)` plus `FIGURE_INSTRUCTIONS` |
| `prompt is too long` / `context length exceeded` after switching models in the web UI | The chat grew under a model with a large window (a local one, often 256k) and the whole history is replayed to the model now chosen | Start a new chat for the new model. KAME's agent trims the oldest tool results and figures once the history passes `KAME_PYAI_HISTORY_TOKENS` (default 150000); lower it in the settings file to trim earlier. Your own module: `capabilities=[..., *kame_history_budget()]` |
| `Tool 'tree' exceeded max retries count of 1` (or another tool's name) | pydantic-ai gives each tool one retry, and before this was fixed it counted every KAME tool error — two wrong node paths while looking for the temperature controller were enough to end the run. What still counts is a tool call whose arguments did not validate, most often a long script cut off by the output limit | Current builds let KAME's tool errors through as information and allow 3 retries. If it still happens, raise `KAME_PYAI_MAX_TOKENS` (below), or ask for the code in smaller steps |
| `Model token limit (provider default) exceeded before any response was generated` | The model spent its whole output allowance before writing anything — on thinking, for a model that thinks. pydantic-ai asks Claude for only 4096 tokens unless told otherwise | Current builds give Claude models 32000. For another provider, or for more, put `KAME_PYAI_MAX_TOKENS=64000` in the settings file and start a new chat |
| A long job cannot be stopped | The code never reports progress, so there is no point at which a stop can be honoured | Ask the assistant to report progress every iteration |

## Technical notes

- The server connects to KAME's embedded IPython kernel over ZMQ
  (`jupyter_client`), and speaks either stdio or HTTP to the client.
- `kame_python_api.md` is read by the assistant before it writes code, which
  removes most trial and error.
- With two KAMEs running, the connection files in your home directory
  (`~/.kame_kernel_connection.json`, `~/.kame_mcp_url`) and the notebook
  workspace's `.mcp.json` belong to the one holding the lock file; one in
  lock mode (see [Reading beside a measurement](#reading-beside-a-measurement))
  neither writes nor removes them. A client a KAME launches itself — Claude
  Code, Codex or Pydantic AI from the Script pane — reaches that KAME in
  either mode. Anything else, such as a desktop app's registered entry or
  your own script reading `~/.kame_mcp_url`, reaches the lock holder.
- The server and a `kame-measurement` skill are also packaged as one plugin
  directory, in both the Claude Code format and the cross-vendor
  [Agent Plugins 1.0.0](https://agent-plugins.org/) format.
- To our knowledge this is the first measurement software to integrate an MCP
  server, allowing an assistant to interact with instruments directly.

# FAQ

### GPIB Communication Errors?

Common causes are wrong addresses or cables that are too long, but occasionally there are compatibility issues between instruments. Older Oxford instruments, the YOKOGAWA 7651, and Cryocon do not fully comply with the IEEE 488.2 standard, which can cause problems when many instruments are connected. Try reducing the number of instruments or switching some to serial communication.

### Serial Port Settings?

Unless specified otherwise above, 9600 bps, no parity.

### Using Instruments Not Supported by KAME?

You need to create a driver. You can create one by referencing the modules/ folder in the source code, but if it is difficult, contact Kitagawa. Adding a new digital voltmeter model requires only minor work. To create a driver in Python, refer to modules/python.

# Appendix (obsolete)

## NMR System Using NI DAQmx Devices (Pulser and Oscilloscope/Averager)

I use a S-series PCI-6111 (2ch, 12-bit, 5 MSps) as the A-D converter. When using QAM for modulation, the D-A conversion portion is also used. The higher-end PCI-6115 can also be used.

Internally, all data is taken into a ring buffer in real time and accumulated in software. Therefore, regardless of the repetition time, data is not lost as long as the acquisition ranges do not overlap. The number of averages is unlimited, but since the DSO driver accumulates in 32-bit, accumulations exceeding 65536 must be done in combination with the NMR Echo driver.

For the pulser, I use an M-series PCIe-6251 (DIO 8ch, 10 MHz). The PCI-6220 can also be used, though it is slower. The PCIe-6251 is discontinued; operation of its successor PCIe-6351 has not yet been verified.

Other required external terminals etc.:

For PCI-6111: SH68-68-EP × 1, BNC-2110 × 1

For PCIe-6251: CB-68LPR × 1, SHC68-68EPM × 1, CA-1000 Box × 1, CA-1000 Rack Mount × 1 set, CA-1000 BNC Panel × 4, CA-1000 Cover × 5

are used.

Also, an RTSI cable connection is required for clock/trigger synchronization between the two boards.

The CA-1000 BNC panel uses isolated BNCs, but these must be replaced with non-isolated BNCs; otherwise, glitches will be observed mixed into the NMR echo.

#### S-Series Devices

AI0,1 (2ch) or AI0-3 (4ch) are the input terminals for A-D conversion. In NMR, connect to the PSD output of the receiver. Note that some receivers have the 0° and 90° ports swapped.

Select “National Instruments DAQ as DSO” as the driver.

When using QAM for modulation, select “NMR pulser NI-DAQ M Series with S Series” as the pulser driver, and select the S-series for the second interface. Connect AO0,1 to the QAM.

#### M-Series Device Pulser Connections

When not using QAM, select “NMR pulser NI-DAQ digital output only” as the pulser driver.

When using the S-series as a DSO, in the DSO “Trigger Settings”, select the appropriate pulser line for “Source”. Since triggering is done in software, a physically nonexistent port is fine. It is recommended to set port 8 to “Trig1” and set “Source” to “Pulser name/line8”, which places the trigger at the 2τ position. Due to software triggering, after changing the DSO vertical/horizontal axis settings, you must turn the pulser OFF/ON again or triggering will not work.

This applies to all pulsers: do not connect to a powered-off instrument or terminate in 50Ω while outputting. This is nearly the same as a short circuit.

In the OFF state, ports are open, so the GATE and PRE-GATE ports should be pulled to GND through several kΩ.

Refer to the following photo for connections.

Port 7 is reserved for internal operation (though it can be changed in settings). It is used to pause counting and rest the board when there are no signal changes from the pulser. In that case, connect P0.7 (J48) and PFI4 (J41) (blue wire in the photo). Also, in the NMR pulser settings under “More Settings”, set port 7 to “Pausing (PFI4)”.

The connection table is as follows. (Port) (DAQ Port Name) (Terminal No.) Port 0: P0.0 J52; Port 1: P0.1 J17; Port 2: P0.2 J49; Port 3: P0.3 J47; Port 4: P0.4 J19; Port 5: P0.5 J51; Port 6: P0.6 J16; Port 7: P0.7 J48 / PFI4 J41; GND: D-GND: any of 4,7,9,12,13,15,18,35,36,44,50,53

![](media/image1.jpeg)![](media/image2.jpeg)![](media/image3.jpeg)
