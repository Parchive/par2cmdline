# par2cmdline

**par2cmdline** is a PAR 2.0 compatible file verification and repair tool.

To see the ongoing development see: <https://github.com/parchive/par2cmdline>

OpenMP multithreading was originally developed by Jussi Kansanen: <https://github.com/jkansanen/par2cmdline-mt>

The original development was done on Sourceforge but stalled.

For more information from the original authors see <https://parchive.github.io/>

This is also the place for details on the PAR 2.0 specification and discussion of all things PAR.

## What exactly is par2cmdline?

par2cmdline is a program for creating and using PAR2 files to detect damage in data files and repair them if necessary. It can be used with any kind of file.

## Why is PAR 2.0 better than PAR 1.0?

 * It is not necessary to split a single large file into many equal-sized small files (although you can still do so if you wish).

 * There is no loss of efficiency when operating on multiple files of different sizes.

 * It is possible to repair damaged files (using exactly the amount of recovery data that corresponds to the amount of damage), rather than requiring the complete reconstruction of the damaged file.

 * Recovery files may be of different sizes making it possible to obtain exactly the amount of recovery data required to carry out a repair.

 * Because damaged data files are still useable during the recovery process, less recovery data is required to achieve a successful repair. It is therefore not necessary to create as much recovery data in the first place to achieve the same level of protection.

 * You can protect up to 32768 files rather than the 256 that PAR 1.0 is limited to.

 * Damaged or incomplete recovery files can also be used during the recovery process in the same way that damaged data files can.

 * PAR 2.0 requires less recovery data to provide the same level of  protection from damage compared with PAR 1.0.

## Does PAR 2.0 have any disadvantages?

Yes, there is one disadvantage:

 * All PAR 2.0 program will take somewhat longer to create recovery files than a PAR 1.0 program does.

This disadvantage is considerably mitigated by the fact that you don't need to create as much recovery data in the first place to provide the same level of protection against loss and damage.

## Project Goals

- Be the reference implementation for par2 handling
- If the readability of the reference can be maintained open for all sorts performance optimizations
- Be usable as a library, of which the command line is one application

## Compiling par2cmdline

You should have received par2cmdline in the form of source code which you can compile on your computer. You may optionally have received a precompiled version of the program for your operating system.

If you have only downloaded a precompiled executable, then the source code should be available from the same location where you downloaded the executable from.

On Windows, open the source directory in Visual Studio, which offers the x64
Debug and x64 Release configurations in *CMakePresets.json*, or build it from a
command prompt:

    cmake -B build-cmake -A x64
    cmake --build build-cmake --config Release
    ctest --test-dir build-cmake -C Release

You should then copy *par2.exe* to an appropriate location that is on your path.

That *par2.exe* needs the Visual C++ runtime. Add
`-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` to the first command for one which
carries the runtime with it, as the released executables do.

To compile on Linux and other Unix variants use the following commands:

    cmake -B build-cmake -DCMAKE_BUILD_TYPE=Release
    cmake --build build-cmake -j"$(getconf _NPROCESSORS_ONLN)"
    ctest --test-dir build-cmake
    cmake --install build-cmake

or through the presets, with CMake 3.21 or later:

    cmake --preset release
    cmake --build --preset release
    ctest --preset release

For FreeBSD you must install the following dependencies:

    pkg install git cmake

The build takes the following options:

    -DPAR2_BUILD_TOOL=OFF     build only the library
    -DPAR2_BUILD_TESTS=OFF    skip the test suite
    -DPAR2_INSTALL=OFF        skip the install rules
    -DPAR2_KEEP_ASSERTS=ON    keep assert checks in an optimised build
    -DPAR2_SYSTEM_CXXOPTS=ON  use the system's cxxopts rather than the copy in libs
    -DPAR2_DEFAULT_THREADS=N  use N threads where no count is given, not one per CPU

`PAR2_REFERENCE_PROCESSOR`, `PAR2_REFERENCE_HASHER` and `PAR2_REFERENCE_MD5` are
for [an application with implementations of its own](#leaving-out-the-built-in-implementations).

To cross-compile, name one of the toolchain files in *cmake/toolchains*:

    cmake -B build-windows -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/x86_64-w64-mingw32.cmake
    cmake --build build-windows

There is one for Windows with MinGW-w64 (*x86_64-w64-mingw32.cmake*), one each
for 64-bit Arm, 32-bit Arm and s390x Linux (*aarch64-linux-gnu.cmake*,
*arm-linux-gnueabihf.cmake* and *s390x-linux-gnu.cmake*), and one for FreeBSD,
which also needs a sysroot (*freebsd.cmake* says how to give it one).

With the emulator a toolchain file looks for installed - Wine for Windows,
qemu-user for Linux - ctest runs the tests of the cross build under it. The test
scripts run the *par2* executable directly, which for Linux needs qemu
registered with binfmt_misc, as the qemu-user-static package does.

To use par2cmdline from an application rather than from the command line, see
*Using par2cmdline as a library* below.

## Using par2cmdline

The command line parameters for par2cmdline are as follow:

    par2 -h  : show this help
    par2 -V  : show version
    par2 -VV : show version and copyright

    par2 c(reate) [options] <PAR2 file> [files]
    par2 v(erify) [options] <PAR2 file> [files]
    par2 r(epair) [options] <PAR2 file> [files]

  Also:

    par2create [options] <PAR2 file> [files]
    par2verify [options] <PAR2 file> [files]
    par2repair [options] <PAR2 file> [files]

  Options, which come before the names (everything from the first name on is a file name):

    -a, --archive <file>      : Set the main PAR2 archive name
                                required on create, optional for verify and repair
    -B, --basepath <path>     : Set the basepath to use as reference for the datafiles
    -v, --verbose [-v]        : Be more verbose
    -q, --quiet [-q]          : Be more quiet (-qq gives silence)
    -m, --memory <n>          : Memory (in MB) to use
    -t, --threads <n>         : Number of threads to use (Auto-detected)
    -T, --file-threads <n>    : Number of files hashed in parallel
    -h, --help                : Show the help
    -V, --version [-V]        : Show the version (-VV adds the copyright)

  Verify and repair:

    -p, --purge               : Purge backup files and par files on successful recovery or
                                when no recovery is needed
    -O, --rename-only         : Rename-only mode (skip files that are not perfect matches,
                                useful for quickly fixing renamed files)
    -N, --data-skipping       : Data skipping (find badly mispositioned data blocks)
    -S, --skip-leaway <n>     : Skip leaway (distance +/- from expected block position)
        --full-hash           : Also check the hash of the whole of each file
    -i, --in-place            : Repair damaged files in place, without a backup
                                (repair only, not with -N)

  Create:

    -b, --block-count <n>     : Set the Block-Count
    -s, --block-size <n>      : Set the Block-Size (don't use both -b and -s)
    -r, --redundancy <n>      : Level of redundancy (%)
        --redundancy-size <n> : Total size of the PAR2 files, in bytes or with
                                k, m or g after the number (-r<c><n>, with <c> one
                                of k, m or g, does the same)
    -c, --recovery-blocks <n> : Recovery block count (don't use both -r and -c)
    -f, --first-recovery-block <n>
                              : First Recovery-Block-Number
    -u, --uniform             : Uniform recovery file sizes
    -l, --limit               : Recovery files grow in size as by default, but none
                                holds more than the largest source file
                                (don't use both -u and -l)
    -n, --recovery-files <n>  : Number of recovery files (max 31) (don't use both -n and -l)
    -R, --recurse             : Recurse into subdirectories for the files a wildcard matches
    -L, --follow-symlinks     : Follow symlinks to files when scanning for source files
                                (POSIX only, use at your own risk)

    --                        : Treat all following arguments as filenames
    @<file>                   : Process a listing of files in a text file (or bare @ to read
                                it from stdin)

If you wish to create PAR2 files for a single source file, you may leave out the name of the PAR2 file from the command line. par2cmdline will then assume that you wish to base the filenames for the PAR2 files on the name of the source file.

You may also leave off the .par2 file extension when verifying and repairing.

## Creating PAR2 files

With PAR 2.0 you can create PAR2 recovery files for as few as 1 or as many as 32768 files. If you wanted to create PAR1 recovery files for a single file you were forced to split the file into multiple parts and RAR was frequently used for this purpose. You do NOT need to split files with PAR 2.0.

To create PAR 2 recovery files for a single data file (e.g. one called *test.mpg*), you can use the following command:

    par2 create test.mpg.par2 test.mpg

If *test.mpg* is an 800 MB file, then this will create a total of 8 PAR2 files with the following filenames (taking roughly 6 minutes on a PC with a 1500 MHz CPU):

    test.mpg.par2          - This is an index file for verification only
    test.mpg.vol00+01.par2 - Recovery file with 1 recovery block
    test.mpg.vol01+02.par2 - Recovery file with 2 recovery blocks
    test.mpg.vol03+04.par2 - Recovery file with 4 recovery blocks
    test.mpg.vol07+08.par2 - Recovery file with 8 recovery blocks
    test.mpg.vol15+16.par2 - Recovery file with 16 recovery blocks
    test.mpg.vol31+32.par2 - Recovery file with 32 recovery blocks
    test.mpg.vol63+37.par2 - Recovery file with 37 recovery blocks

The *test.mpg.par2* file is 39 KB in size and the other files vary in size from 443 KB to 15 MB.

These PAR2 files will enable the recovery of up to 100 errors totalling 40 MB of lost or damaged data from the original *test.mpg* file when it and the PAR2 files are posted on UseNet.

When posting on UseNet it is recommended that you use the `-s` option to set a blocksize that is equal to the Article size that you will use to post the data file. If you wanted to post the test.mpg file using an article size of 300 KB then the command you would type is:

    par2 create -s307200 test.mpg.par2 test.mpg

This will create 9 PAR2 files instead of 8, and they will be capable of correcting up to 134 errors totalling 40 MB. It will take roughly 8 minutes to create the recovery files this time.

In both of these two examples, the total quantity of recovery data created was 40 MB (which is 5% of 800 MB). If you wish to create a greater or lesser quantity of recovery data, you can use the `-r` option.

To create 10% recovery data instead of the default of 5% and also to use a block size of 300 KB, you would use the following command:

    par2 create -s307200 -r10 test.mpg.par2 test.mpg

This would also create 9 PAR2 files, but they would be able to correct up to 269 errors totalling 80 MB. Since twice as much recovery data is created, it will take about 16 minutes to do so with a 1500 MHz CPU.

The `-u` and `-n` options can be used to control exactly how many recovery files are created and how the recovery blocks are distributed among them. They do not affect the total quantity of recovery data created, unless you ask for a total size as below.

The `-f` option is used when you create additional recovery data e.g. if you have already created 10% and want another 5% then you might use the following command:

    par2 create -s307200 -r5 -f300 test.mpg.par2 test.mpg

This specifies the same block size (which is a requirement for additional recovery files), 5% recovery data, and a first block number of 300.

The `-m` option controls how much memory par2cmdline uses. It defaults to an eighth of total physical memory, or of the limit on a container or cgroup where that is lower, and to no less than 256 MB where there is more than that.

When creating PAR2 recovery files you might want to fill up a storage medium like a DVD or a Blu-Ray. Therefore we can set the target size of the recovery files by issuing the following command:

    par2 create -rm200 recovery.par2 *

The resulting sum of the PAR2 files approaches the requested size without going over it. Every PAR2 file also holds the checksums of the source blocks, the larger ones several times over, so some sizes are too small to meet. par2 then creates one recovery block for each recovery file, and warns that the result is over the size. Fewer source blocks (`-b`) or recovery files (`-n`) leave more room for recovery data.

## Creating PAR2 files for multiple data files

When creating PAR2 recovery files from multiple data files, you must specify the base filename to use for the par2 files and the names of all of the data files.

If *test.mpg* had been split into multiple RAR files, then you could use:

    par2 create test.mpg.rar.par2 test.mpg.part*.rar

The filename _test.mpg.rar.par2_ states what you want the PAR2 files to be called and _test.mpg.part*.rar_ should select all of the RAR files.

## Verifying and repairing

When using PAR2 recovery files to verify or repair the data files from which they were created, you only need to specify the filename of one of the PAR2 files to par2cmdline:

    par2 verify test.mpg.par2

This tells par2cmdline to use the information in _test.mpg.par2_ to verify the data files.

par2cmdline will automatically search for the other PAR2 files that were created and use the information they contain to determine the filenames of the original data files and then to verify them.

If all of the data files are OK, then par2cmdline will report that repair will not be required.

If any of the data files are missing or damaged, par2cmdline will report the details of what it has found. If the recovery files contain enough recovery blocks to repair the damage, you will be told that repair is possible. Otherwise you will be told exactly how many recovery blocks will be required in order to repair.

To carry out a repair use the following command:

    par2 repair test.mpg.par2

This tells par2cmdline to verify and if possible repair any damaged or missing files. When a repair is carried out, each file that is repaired will be verified to confirm that the repair was successful.

A damaged file is not changed by a repair: it is renamed with a numbered extension, such as _test.mpg.1_, and a repaired copy is written in its place, so a repair needs room for a second copy of each damaged file.

The `-i` option repairs a damaged file in place instead, writing only the blocks which are wrong. It needs no extra space and writes far less, but it keeps no backup:

  * Whatever those blocks held is lost, even if the difference was a change you meant to make.
  * Do not use it on a file something else may still be writing, such as a download in progress.

A file which cannot be repaired in place is repaired as it would be without `-i`, with a backup. That includes a file with more than one hard link, whose other names keep their old contents. If a repair in place is stopped part way, the file is left as it is, and repairing it again finishes the job. `-i` cannot be used with `-N`.

## Misnamed and incomplete data files

If any of the recovery files or data files have a wrong filename, then par2cmdline will not automatically find and scan them.

To have par2cmdline scan such files, you must include them on the command line when attempting to verify or repair.

e.g.:

    par2 r test.mpg.par2 other.mpg

This tells par2cmdline to scan the file called *other.mpg* to see if it contains any data belonging to the original data files.

If one of the extra files specified in this way is scanned and is an exact match for a data file, then the repair process will rename the file so that it has the correct filename.

Because par2cmdline is designed to be able to find good data within a damaged file, it can do the same with incomplete files downloaded from UseNet. If some of the articles for a file are missing, you should still download the file and save it to disk for par2cmdline to scan. If you do this then you may find that you can carry out a repair in a situation where you would not otherwise have sufficient recovery data.

Extra files are only scanned when the repair needs them: when a data file is missing under its own name or has nothing usable on disk, or when more blocks are missing than there are recovery blocks.

You can have par2cmdline scan all files that are in the current directory using a command such as:

    par2 r test.mpg.par2 *

## What to do when you are told you need more recovery blocks

If par2cmdline determines that any of the data files are damaged or missing and finds that there is insufficient recovery data to effect a repair, you will be told that you need a certain number of recovery blocks. You can obtain these by downloading additional recovery files.

In order to make things easy, PAR2 files have filenames that tell you exactly how many recovery blocks each one contains.

Assuming that the following command was used to create recovery data:

    par2 c -b1000 -r5 test.mpg

Then the recovery files that are created would be called:

    test.mpg.par2
    test.mpg.vol00+01.par2
    test.mpg.vol01+02.par2
    test.mpg.vol03+04.par2
    test.mpg.vol07+08.par2
    test.mpg.vol15+16.par2
    test.mpg.vol31+19.par2

The first file in this list does not contain any recovery data, it only contains information to verify the data files.

Each of the other files contains a different number of recovery blocks. The number after the '+' sign is the number of recovery blocks and the number preceding the '+' sign is the block number of the first recovery block in that file.

If par2cmdline told you that you needed 10 recovery blocks, then you would need *test.mpg.vol01+02.par2* and *test.mpg.vol07+08.par*. You might of course choose to fetch *test.mpg.vol15+16.par2* instead (in which case you would have an extra 6 recovery blocks which would not be used for the repair).

## Using par2cmdline as a library

par2cmdline is also a library, which an application links to create, verify
and repair PAR2 sets itself. Its public headers are in *include/par2*, and
*libpar2.h* documents every call.

An application embeds it with either `add_subdirectory` or, once it is
installed, `find_package(par2)`:

    find_package(par2 REQUIRED)
    target_link_libraries(app PRIVATE par2::par2)

A `Par2Verifier` verifies and repairs one set:

    #include <par2/libpar2.h>

    par2::Par2Verifier verifier("downloads/");
    verifier.AddPar2File("downloads/data.par2");

    par2::Result result = verifier.Verify();
    if (result == par2::eRepairPossible)
      result = verifier.Repair();

and a `Par2Creator` creates one:

    par2::Par2Creator creator("data/");
    creator.SetSourceFiles({"data/a.bin", "data/b.bin"});
    creator.SetSourceBlockCount(2000);
    creator.SetRedundancy(10);

    par2::Result result = creator.Create("data/backup.par2");

When a call fails, `GetLastError` says why.

Neither handle writes anything to the console. The application follows the
work through a `Par2Observer`, given to `SetObserver`, which is told:

 * how far through each step of the work it is, and which step that is
 * each file as it is started and finished, and what was found in it
 * each file the work wrote, once it is written in full
 * every error and warning as it is found
 * the details the command line prints with `-v` and `-vv`, when the handle is
   given a verbosity with `SetVerbosity`

A verifier can also:

 * read the PAR2 files one at a time as they arrive, and scan the data files
   one at a time with `VerifyFile`
 * be told which blocks of a file are already known to be intact or missing,
   so that they are neither read nor searched for again (`SetKnownBlocks`)
 * look among the extra files only for the set's files under another name,
   passing over the rest (`SetRenameOnly`)
 * report the block checksums the set records, which blocks a scan found, the
   files it found under another name and the damaged files a repair renamed
   out of the way
 * be stopped from another thread with `Cancel`

An application can supply its own implementations of the Reed-Solomon
computation, of the block hashing and of every other MD5 the library takes,
through the `Processor`, `Hasher` and `MD5Stream` interfaces in *processor.h*,
*hasher.h* and *md5stream.h*, by passing a `Backends` to the handle.

A `Storage` in the same `Backends`, from *storage.h*, lets a verifier read and
repair data files which are not plain files on disk, such as ones held in
memory or inside a container.

To run the command line itself with those implementations in place of the ones
built in, link `par2::cli` and call `par2::run`:

    #include <iostream>
    #include <par2/cli.h>

    int main(int argc, char *argv[])
    {
      par2::Backends backends;
      backends.processor = ...;

      return par2::run(argc, argv, std::cout, std::cerr, backends);
    }

`par2::cancel` stops a run from another thread, which then returns
`eCancelled`. The tool calls it on Ctrl+C.

### Testing your own implementations

The `par2` tool can be built with them, and the integration tests then run on
that tool. Before adding par2cmdline to a CMake project, define a target which
supplies them and name it in `PAR2_BACKENDS`:

    add_library(my_backends STATIC my_backends.cpp)
    target_link_libraries(my_backends PUBLIC par2::par2)

    set(PAR2_BUILD_TOOL ON)
    set(PAR2_BUILD_TESTS ON)
    set(PAR2_BACKENDS my_backends)
    add_subdirectory(par2cmdline)

The target defines the function which the tool gets them from:

    #include <par2/backends.h>

    par2::Backends SuppliedBackends(void)
    {
      par2::Backends backends;
      backends.processor = ...;

      return backends;
    }

Then run the integration tests:

    ctest --test-dir build/par2cmdline -R "^test[0-9]"

They expect data files to be on disk, so leave `storage` empty. The unit tests
use the built-in implementations whatever is supplied. *tests/embed* is a
complete example.

### Leaving out the built-in implementations

An application which supplies its own can build the library without the ones it
replaces:

    -DPAR2_REFERENCE_PROCESSOR=OFF  leave out the processor, and the matrix and tables it uses
    -DPAR2_REFERENCE_HASHER=OFF     leave out the block hasher
    -DPAR2_REFERENCE_MD5=OFF        leave out the MD5, which the block hasher needs too

Nearly all of the size saved is the processor's. Without it the library cannot
give a `Processor` its factors, so the application's has to work them out itself,
by taking what `OfferRecoveryExponents` and `OfferErasures` offer.

A call which needs an implementation that was neither supplied nor built in
fails with `ecBackendMissing`. Everything needs the hasher and the MD5 stream, and
making recovery blocks or rebuilding from them needs the processor.

The `par2` tool and the integration tests can still be built with the
implementations [`PAR2_BACKENDS` supplies](#testing-your-own-implementations), and
otherwise have to be turned off. The unit tests are left out.

## Reed-Solomon Coding

PAR2 uses Reed-Solomon Coding to perform its calculations. For details of this coding technique try the following link:

[**A Tutorial on Reed-Solomon Coding for Fault-Tolerance in RAID-like Systems**](http://web.eecs.utk.edu/~plank/plank/papers/CS-96-332.html)

## Compared to par2cmdline forks

Key changes of these forks, over the original upstream par2cmdline, is performance improvements using a variety of techniques.

**[par2cmdline-tbb](https://web.archive.org/web/20150526072258/http://www.chuchusoft.com/par2_tbb)**

* adds multi-threading via TBB
* adds MMX optimized routines for GF16 computation (from phpar2)
* adds support for concurrency during creation/verification/repair
* adds experimental CUDA (GPU) support
* async I/O
* only available on x86 platforms, due to use of [Intel TBB](https://www.intel.com/content/www/us/en/developer/articles/guide/get-started-with-tbb.html) and x86 assembly
* [archived sources](https://github.com/jcfp/par2tbb-chuchusoft-sources)

**[phpar2](http://www.paulhoule.com/phpar2/index.php)**

* adds multi-threading
* adds MMX optimized routines for GF16 computation
* assembly optimized MD5 routine
* only available on x86 Windows platforms, due to use of x86 assembly and Windows API reliance

**[par2cmdline-turbo](https://github.com/animetosho/par2cmdline-turbo)**

* the above forks were based off the original par2cmdline (0.4?), whereas this fork is based off (at time of writing) the latest ‘mainline’ fork (0.8.1 with unreleased changes)
* faster GF16 techniques, taking advantage of modern SIMD extensions, are used instead of MMX
* faster CRC32 implementations
* uses stitched MD5+CRC32 hashing
* accelerates matrix inversion
* does not add support for async I/O, though it might get some due to the async nature of ParPar’s GF16 backend
* does not add GPU computation (but ParPar has elementary OpenCL support, so might arrive in the future)
* optimizations for ARM and RISC-V CPUs
* cross-platform support
