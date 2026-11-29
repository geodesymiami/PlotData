#! /usr/bin/env python3
import os
import re
import sys
import math
import glob
import shutil
import logging
import subprocess
import numpy as np
import pandas as pd
import multiprocessing
from pathlib import Path
from pyproj import Transformer
from scipy.ndimage import zoom
from mintpy.utils import readfile
from mintpy.objects import HDFEOS
from datetime import datetime, date
from mintpy.cli import generate_mask
from scipy.interpolate import interp1d
from mintpy.utils import utils, writefile

try:
    from mintpy.save_hdfeos5 import polygon_corners_string
except ImportError:
    # Upstream MintPy omits this helper; MinSAR adds it in additions/mintpy/save_hdfeos5.py.
    from shapely import wkt as _wkt

    def polygon_corners_string(polygon_str: str) -> str:
        """Corners string like S0081W09112_S0081W09130_... from a WKT POLYGON."""

        def fmt_lat(lat: float) -> str:
            val = int(round(abs(lat) * 100))
            return f"{'N' if lat >= 0 else 'S'}{val:04d}"

        def fmt_lon(lon: float) -> str:
            val = int(round(abs(lon) * 100))
            return f"{'E' if lon >= 0 else 'W'}{val:05d}"

        poly = _wkt.loads(polygon_str)
        coords = list(poly.exterior.coords)[:-1]
        corners = [(lat, lon) for lon, lat in coords]
        parts = [f"{fmt_lat(lat)}{fmt_lon(lon)}" for (lat, lon) in corners]
        return "_".join(parts)


UPDATE_X_MAX_AGE_DAYS = 31


def detect_direction_from_name(fname, asc_tokens=None, desc_tokens=None, default=None):
    """
    Robustly decide 'ascending' / 'descending' from a filename/string.
    - tokenizes on non-alnum characters and matches whole tokens first.
    - falls back to substring search for compatibility.
    """
    s = str(fname).lower()
    tokens = set(re.findall(r'[a-z0-9]+', s))

    asc_tokens = {t.lower() for t in (asc_tokens or ['sena', 'cska', 'asc'])}
    desc_tokens = {t.lower() for t in (desc_tokens or ['send', 'cskd', 'desc'])}

    # match whole tokens
    if tokens & asc_tokens:
        return 'ascending'
    if tokens & desc_tokens:
        return 'descending'

    # fallback substring match (keeps backward compatibility)
    for t in asc_tokens:
        if t in s:
            return 'ascending'
    for t in desc_tokens:
        if t in s:
            return 'descending'

    return default


def read_best_values(file, params=None):
    df = pd.read_csv(file)
    row = df.iloc[0]  # best-fit row

    sources = {}
    terms = ["xcen", "ycen", "depth", "radius", "ytlc", "xtlc", "dtlc", "s_axis_max", "ratio", "strike", "dip", "length", "width"]

    if params:
        terms.extend(params)

    for col in df.columns:
        for term in terms:
            # Match columns with the term and optional "_<n>", excluding those ending with "sigma"
            m = re.match(fr"({term})(?:_(\d+))?(?<!sigma)$", col)

            if m:
                feature = m.group(1)  # Extract the feature name (e.g., "xcen", "s_axis_max")
                idx = m.group(2) if m.group(2) else "1"  # Default index = 1 if no "_<n>"

                # Group by source index
                if idx not in sources:
                    sources[idx] = {}

                sources[idx][feature] = row[col]
                break

    return sources


def configure_logging(directory=None):
    """Configure logging for the application.

    - Quiet noisy third-party loggers.
    - Configure the root logger to write to the first processor's log file.
    - Log the invoking command, but only record the script name (basename),
      not the full path.

    Parameters
    ----------
    processors : list
        List of ProcessData instances; the first element is used to determine
        the output directory for the log file.
    """
    noisy = ('ipykernel', 'ipykernel.comm', 'jupyter_client', 'zmq', 'tornado', 'asyncio', 'matplotlib')
    for name in noisy:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Ensure processors exists and has directory attribute
    log_dir = None
    if directory:
        log_dir = directory
    else:
        log_dir = os.getcwd()

    # Configure logging to write to a log file
    logging.basicConfig(filename=os.path.join(log_dir, 'log'), level=logging.INFO,
                        format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d')

    # Log the command-line command but only the script basename (not full path)
    script_name = os.path.basename(sys.argv[0]) if len(sys.argv) > 0 else ''
    rest = ' '.join(sys.argv[1:]) if len(sys.argv) > 1 else ''
    cmd_command = f"{script_name} {rest}".strip()
    logging.info(cmd_command)


def abbreviate_paths_in_command_message(msg):
    """Replace known absolute paths with env-var tokens for compact log lines."""
    tokens = msg.split(' ')
    tokens_mod = []
    for token in tokens:
        sampledir = os.getenv('SAMPLESDIR')
        if sampledir and sampledir in token:
            token = token.replace(sampledir, '$SAMPLESDIR')
        templates = os.getenv('TEMPLATES')
        if templates and templates in token:
            token = token.replace(templates, '$TE')
        scratchdir = os.getenv('SCRATCHDIR')
        if scratchdir and scratchdir in token:
            token = token.replace(scratchdir, '$SCRATCHDIR')
        tokens_mod.append(token)
    return ' '.join(tokens_mod)


def append_project_command_log(log_dir, message):
    """Append a timestamped command line to log_dir/log (minsar message_rsmas style)."""
    if not log_dir:
        return
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'log')
    date_str = datetime.strftime(datetime.now(), '%Y%m%d-%H:%M')
    msg = abbreviate_paths_in_command_message(message)
    line = f"{date_str} + {msg}"
    print(line)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_plot_output_basename(project, tag_string, plot_label, start_date, end_date):
    """Build output stem, e.g. Etna_Pernicarna_vectors_20141020_20260626 or Etna_vectors_...."""
    tag_string = (tag_string or '').strip()
    if tag_string:
        return f"{project}_{tag_string}_{plot_label}_{start_date}_{end_date}"
    return f"{project}_{plot_label}_{start_date}_{end_date}"


def format_section_header_suffix(line, section_string=None):
    """Format --section value for vector profile header brackets."""
    if section_string:
        return section_string
    if isinstance(line, float):
        return str(line)
    return f"{line[1][0]}:{line[0][0]},{line[1][1]}:{line[0][1]}"


def write_vectors_profile_txt(out_path, rows, section_suffix):
    """Write vector profile data: header on line 1, samples from line 2."""
    header = f"lat lon elevation_m horz vert distance_km [{section_suffix}]"
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(header + '\n')
        for lat, lon, elev, horz, vert, dist_km in rows:
            f.write(
                f"{lat:.8f} {lon:.8f} {elev:.3f} {horz:.6f} {vert:.6f} {dist_km:.6f}\n"
            )


def use_x_placeholder_for_update(last_date_ymd, today=None, max_age_days=UPDATE_X_MAX_AGE_DAYS):
    """Return True if end date should be replaced by XXXXXXXX."""
    if today is None:
        today = date.today()
    last = datetime.strptime(last_date_ymd[0:10], '%Y-%m-%d').date()
    return (today - last).days <= max(0, int(max_age_days))


def get_output_filename(metadata, template, direction=None, today=None):
    """Get output file name of HDF-EOS5 time-series file."""
    SAT = metadata['mission']
    # SW = metadata['beam_mode']
    # if metadata['beam_swath']:
    #     SW += str(metadata['beam_swath'])
    RELORB = "{:03d}".format(int(metadata['relative_orbit']))
    RELORB2 = "{:03d}".format(int(metadata['relative_orbit_second']))

    method_str = metadata.get('post_processing_method', 'MintPy').lower()
    if method_str in ('mintpy', 'miaplpy') and metadata.get('post_processing_looks'):
        method_str = f"{method_str}_{metadata['post_processing_looks']}"


    DATE1 = datetime.strptime(metadata['first_date'], '%Y-%m-%d').strftime('%Y%m%d')
    DATE2 = datetime.strptime(metadata['last_date'], '%Y-%m-%d').strftime('%Y%m%d')

    # prefer explicit flag from metadata if present; fall back to passed flag
    update_flag =  (str(metadata.get('cfg.mintpy.save.hdfEos5.update', '')).lower() == 'yes') or False
    if update_flag and use_x_placeholder_for_update(metadata['last_date'], today=today):
        DATE2 = 'XXXXXXXX'

    if direction:
        outName = f'{SAT}_{direction}_{RELORB}_{RELORB2}_{method_str}_{DATE1}-{DATE2}.he5'
    else:
        outName = f'{SAT}_{RELORB}_{RELORB2}_{method_str}_{DATE1}-{DATE2}.he5'

    fbase, fext = os.path.splitext(outName)
    polygon_str =  metadata.get('data_footprint')
    SUB = polygon_corners_string(polygon_str)
    outName = fbase + '_' + SUB + fext

    return outName


def to_date(x) -> date:
    # already a date/datetime
    if isinstance(x, date):
        return x if not isinstance(x, datetime) else x.date()
    # numpy.datetime64
    if isinstance(x, np.datetime64):
        return datetime.strptime(np.datetime_as_string(x, unit='D'), "%Y-%m-%d").date()
    # bytes -> decode
    if isinstance(x, bytes):
        x = x.decode()
    s = str(x)
    # formats we commonly see
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            pass
    # last resort: if integer-like YYYYMMDD
    try:
        return datetime.strptime(s, "%Y%m%d").date()
    except Exception:
        raise ValueError(f"Unrecognized date format: {x!r}")


def resize_to_match(target, reference, name):
    """
    Resize the target array to match the shape of the reference array.

    Parameters:
    target (ndarray): The array to be resized.
    reference (ndarray): The array whose shape will be matched.
    name (str): A name for the target array, used in error messages.

    Returns:
    ndarray: The resized target array if the shapes do not match, otherwise the original target array.

    Raises:
    ValueError: If the target array has an invalid shape (i.e., any dimension is non-positive).
    """

    target = np.asarray(target)
    reference = np.asarray(reference)

    if target.ndim != reference.ndim:
        raise ValueError(
            f"Dimensionality mismatch: {target.ndim}D vs {reference.ndim}D"
        )

    if target.size == 0 or reference.size == 0:
        raise ValueError(f"Empty array for {name}")

    # ------------------------
    # 2D case
    # ------------------------
    if target.ndim == 2:
        zoom_factors = (
            reference.shape[0] / target.shape[0],
            reference.shape[1] / target.shape[1],
        )

        out = zoom(target, zoom_factors, order=1)

        # force exact shape
        out = out[: reference.shape[0], : reference.shape[1]]

        if out.shape != reference.shape:
            pad_y = reference.shape[0] - out.shape[0]
            pad_x = reference.shape[1] - out.shape[1]
            out = np.pad(out, ((0, pad_y), (0, pad_x)), mode="edge")

        return out

    # ------------------------
    # 1D case
    # ------------------------
    if target.ndim == 1:
        zoom_factor = reference.shape[0] / target.shape[0]
        out = zoom(target, zoom_factor, order=1)

        # force exact length
        out = out[: reference.shape[0]]
        if out.shape[0] != reference.shape[0]:
            out = np.pad(
                out,
                (0, reference.shape[0] - out.shape[0]),
                mode="edge",
            )

        return out


    # if target.shape != reference.shape:
    #     if all(dim > 0 for dim in target.shape) and (target.ndim == 2 and reference.ndim ==2):
    #         zoom_factors = (
    #             reference.shape[0] / target.shape[0],
    #             reference.shape[1] / target.shape[1],
    #         )
    #         return zoom(target, zoom_factors, order=1)
    #     else:
    #         raise ValueError(f"Invalid shape for {name}: {target.shape}")
    # return target


def parse_coord_vert(section):
    """
    Parses the section string and extracts the coordinates.

    Args:
        section (str): The section string in the format "lon1 lon2 lat1 lat2".

    Returns:
        tuple: A tuple containing the coordinates as floats.
               The first two elements are the longitude coordinates,
               and the last two elements are the latitude coordinates.
    """
    latitude = []
    longitude = []
    for coord in section.split(','):
        latitude.append(float(coord.split(':')[0]))
        longitude.append(float(coord.split(':')[1]))

    return [(min(longitude), max(longitude)), (min(latitude), max(latitude))]


def extract_temporalCoherence(file_path, coords):
    data, attr = readfile.read(file_path, datasetName='HDFEOS/GRIDS/timeseries/quality/temporalCoherence')
    attr['FILE_TYPE'] = 'temporalCoherence'
    out_file = "geo_temporalCoherence.h5" if coords=="GEO" else "temporalCoherence.h5"
    writefile.write(data, out_file=out_file, metadata=attr)
    print(f"Extracted temporalCoherence -> {out_file}")

    return out_file


def extract_geometry(file_path, coords):
    group_path = 'HDFEOS/GRIDS/timeseries/geometry'
    slices = ['azimuthAngle', 'height', 'incidenceAngle', 'latitude', 'longitude', 'shadowMask', 'slantRangeDistance']
    geo_data = {}
    geo_attr = {}
    for s in slices:
        dset_path = f"{group_path}/{s}"
        try:
            data, attr = readfile.read(file_path, datasetName=dset_path)
            geo_data[s] = data
            if not geo_attr:
                geo_attr = attr
        except Exception as e:
            print(f"Warning: Could not extract slice '{s}' from {dset_path}: {e}", file=sys.stderr)
    geo_attr['FILE_TYPE'] = 'geometry'
    geo_attr['COORDINATES'] = coords
    out_file = "geo_geometryRadar.h5" if coords=="GEO" else "geometryRadar.h5"
    writefile.write(geo_data, out_file=out_file, metadata=geo_attr)
    print(f"Extracted geometry -> {out_file}")

    return out_file


def determine_coordinates(file_path):
    """
    Determine coordinate system from the mask dataset attributes.
    Returns 'GEO' if Y_FIRST is in the attribute keys, else 'RADAR'.
    """
    try:
        _, attr = readfile.read(file_path, datasetName='HDFEOS/GRIDS/timeseries/quality/mask')
        if 'Y_FIRST' in attr.keys():
            print("Detected coordinates: GEO")
            return 'GEO'
    except Exception:
        pass
    print("Detected coordinates: RADAR")
    return 'RADAR'


def create_geometry_file(eos_file, out_folder):
    workdir = os.getcwd()

    print(f'Creating geometry file in: {out_folder}\n')
    os.chdir(out_folder)
    extract_geometry(eos_file, determine_coordinates(eos_file))
    os.chdir(workdir)


def create_mask_file(eos_file, out_folder, mask_trehshold=0.55):
    workdir = os.getcwd()
    # TODO change with extract_temporalCoherence
    print(f'Creating mask file in: {out_folder}\n')
    os.chdir(out_folder)
    temporal_coherence = extract_temporalCoherence(eos_file, determine_coordinates(eos_file))
    mask_temporalCoherence = 'geo_maskTempCoh' if 'geo_' in temporal_coherence else 'maskTempCoh'

    # Always rewrite mask
    cmd = f'{temporal_coherence} -m {mask_trehshold} -o {mask_temporalCoherence}.h5'

    print(f'Running --> generate_mask.py {cmd}\n')
    generate_mask.main(cmd.split())

    os.chdir(workdir)

    return os.path.join(out_folder, mask_temporalCoherence + '.h5')


def get_eos5_file(path, scratch=None):
    if not scratch:
        scratch = os.getenv('SCRATCHDIR')
    if path:
        path = os.path.normpath(path)
    files = glob.glob(path)
    if files and os.path.isfile(files[0]):
        eos_file = files[0]

    elif scratch and os.path.isfile(os.path.join(scratch, path)):
        eos_file = os.path.join(scratch, path)

    else:
        if 'mintpy' in path or 'network' in path:
            files = glob.glob(path + '/*.he5')
        else:
            files = glob.glob(path + '/mintpy/*.he5')

        if len(files) == 0:
            raise Exception('USER ERROR: No HDF5EOS files found in ' + path)

        eos_file = max(files, key=os.path.getmtime)

    print('HDF5EOS file used:', eos_file)
    return eos_file


def get_file_names(path):
    """gets the youngest eos5 file. Path can be:
    MaunaLoaSenAT124
    MaunaLoaSenAT124/mintpy/S1_qq.he5
    ~/onedrive/scratch/MaunaLoaSenAT124/mintpy/S1_qq.he5'
    """
    scratch = os.getenv('SCRATCHDIR')
    eos_file = get_eos5_file(path, scratch)

    metadata = readfile.read_attribute(eos_file)
    velocity_file = 'geo_velocity.h5'
    geometryRadar_file = 'geo_geometryRadar.h5'
    maskTempCoh_file = 'geo_maskTempCoh.h5.h5'

    # Check if geocoded
    if 'Y_STEP' not in metadata:
        velocity_file = (velocity_file.split(os.sep)[-1]).replace('geo_', '')
        geometryRadar_file = geometryRadar_file.split(os.sep)[-1].replace('geo_', '')
        maskTempCoh_file = maskTempCoh_file.split(os.sep)[-1].replace('geo_', '')

    keywords = ['SenD','SenA', 'CskA', 'CskD']
    elements = path.split(os.sep)
    project_dir = None
    for element in elements:
        for keyword in keywords:
            if keyword in element:
                project_dir = element
                project_base_dir = element.split(keyword)[0]
                track_dir = keyword + element.split(keyword)[1]
                break

    project_base_dir = os.path.join(scratch, project_base_dir)
    vel_file = os.path.join(eos_file.rsplit('/', 1)[0], velocity_file)
    geometry_file = os.path.join(project_base_dir, track_dir, geometryRadar_file)
    mask_file = os.path.join(project_base_dir, track_dir, maskTempCoh_file)

    inputs_folder = os.path.join(scratch, project_dir)
    out_vel_file = os.path.join(project_base_dir, track_dir, velocity_file.split(os.sep)[-1])

    return eos_file, vel_file, geometry_file, mask_file, project_base_dir, out_vel_file, inputs_folder


def prepend_scratchdir_if_needed(path):
    """ Prepends $SCRATCHDIR if not in path """

    path_obj = Path(path)
    scratch_dir_obj = Path(os.getenv('SCRATCHDIR'))

    if str(scratch_dir_obj) not in str(path_obj):
        path = os.path.join(scratch_dir_obj, path_obj)

    return path


def save_gbis_plotdata(eos_file, geo_vel_file, start_date_mod, end_date_mod):
    timeseries_file = eos_file.rsplit('/', 1)[0] + '/timeseries_tropHgt_demErr.h5'
    vel_file = geo_vel_file.replace('geo_','')
    geom_file = vel_file.replace('velocity','inputs/geometryRadar')
    print('eos_file', eos_file)

    cmd = f'save_gbis.py {vel_file} -g {os.path.dirname(eos_file)}/inputs/geometryRadar.h5'
    print('save_gbis command:',cmd.split())
    output = subprocess.check_output(cmd.split())


def remove_directory_containing_mintpy_from_path(path):
    mintpy_dir = None
    dirs = path.split('/')
    for i in range(len(dirs) - 1, -1, -1):
        dir = dirs[i]
        if 'mintpy' in dir:
            mintpy_dir = dir
            # Remove the directory and all subsequent directories
            dirs = dirs[:i]
            break
    cleaned_path = '/'.join(dirs)
    return cleaned_path,  mintpy_dir


def find_nearest_start_end_date(fname, start_date, end_date):
    ''' Find nearest dates to start and end dates given as YYYYMMDD '''

    dateList = HDFEOS(fname).get_date_list()
    if start_date and end_date:

        if int(start_date) < int(dateList[0]):
            print(f"No date found earlier than {start_date}" )
            mod_start_date = dateList[0]

        if int(end_date) > int(dateList[-1]):
            print(f"No date found later than {end_date}" )
            mod_end_date = dateList[-1]

        for date in reversed(dateList):
            if int(date) <= int(start_date):
                # print("Date just before start date:", date)
                mod_start_date = date
                break
        for date in reversed(dateList):
            if int(date) <= int(end_date):
                # print("Date just before end date:", date)
                mod_end_date = date
                break
    else:
        mod_start_date = start_date if start_date else dateList[0]
        mod_end_date = end_date if end_date else dateList[-1]

    print('###############################################')
    print(' Period of data:  ', dateList[0], dateList[-1])
    if start_date and end_date:
        print(' Period requested:', start_date, end_date)
    else:
        print(' Period requested:', start_date, end_date)
    print(' Period used:     ', mod_start_date, mod_end_date)
    print('###############################################')

    return mod_start_date, mod_end_date


def get_data_type(file):
    dir = os.path.dirname(file)
    while 'Sen' not in os.path.basename(dir) and 'Csk' not in os.path.basename(dir):
        dir = os.path.dirname(dir)
        if dir == os.path.dirname(dir):  # Check if we have reached the root directory
            break
    if 'Sen' in os.path.basename(dir) or 'Csk' in os.path.basename(dir):
        #print("Directory containing 'Sen' or 'Csk':", dir)
        tmp = dir.split('Sen')[1][0] if 'Sen' in os.path.basename(dir) else dir.split('Csk')[1][0]
        direction = tmp[0]
        if direction == 'A':
            type = 'Asc'
        elif direction == 'D':
            type = 'Desc'
        else:
            raise Exception('USER ERROR: direction is not A or D -- exiting ')
    else:
        #print("File does not contain 'Sen' or 'Csk':", file)
        if 'up.h5' in file:
            type = 'Up'
        elif 'hz.h5' in file:
            type = 'Horz'
        else:
            type = 'Dem'
            #raise Exception('ERROR: file not up.h5 or horz.h5 -- exiting: ' + file)

    return type


def get_dem_extent(atr_dem):
    # get the extent which is required for plotting
    dem_extent = [float(atr_dem['X_FIRST']), float(atr_dem['X_FIRST']) + int(atr_dem['WIDTH'])*float(atr_dem['X_STEP']),
        float(atr_dem['Y_FIRST']) + int(atr_dem['FILE_LENGTH'])*float(atr_dem['Y_STEP']), float(atr_dem['Y_FIRST'])]
    return(dem_extent)


def extract_window(data, metadata, lat, lon, window_size=3):
    coord = utils.coordinate(metadata=metadata)

    length = int(metadata['LENGTH'])
    width = int(metadata['WIDTH'])

    # Check if coordinates fall into the area
    if 'X_FIRST' in metadata.keys():
        x_min = float(metadata['X_FIRST'])
        x_max = float(metadata['X_FIRST']) + float(metadata['X_STEP']) * width
        if lon < x_min or lon > x_max:
            raise ValueError(f"Longitude {lon} is out of bounds. Valid range: {x_min} to {x_max}.")

    if 'Y_FIRST' in metadata.keys():
        y_max = float(metadata['Y_FIRST'])
        y_min = float(metadata['Y_FIRST']) + float(metadata['Y_STEP']) * length
        if lat < y_min or lat > y_max:
            raise ValueError(f"Latitude {lat} is out of bounds. Valid range: {y_min} to {y_max}.")

    if window_size * 2 + 1 > round(length * 0.1) or window_size * 2 + 1 > round(width * 0.1):
        window_size = round(min(round(length * 0.1), round(width * 0.1))/2)
        print(f"Window size is too large, reducing value for consistency to {window_size}\n")

    lat_idx, lon_idx = coord.geo2radar(lat,lon)[0:2]

    # Check if the reference point is within the data coverage
    # if lat_idx < min(length) or lat_idx > max(length) or lon_idx < min(width) or lon_idx > max(width):
    #     raise ValueError('input reference point is OUT of data coverage on file: ' + vel_file)

    # Extract the subarray
    lat_start = max(lat_idx - window_size, 0)
    lat_end = min(lat_idx + window_size + 1, length)
    lon_start = max(lon_idx - window_size, 0)
    lon_end = min(lon_idx + window_size + 1, width)

    # Check if the window outfit the data coverage
    if lat_start<0 or lat_end>length:
        raise ValueError('Latitude range is too large for the data coverage on file: ' + metadata['FILE_PATH'])

    if lon_start<0 or lon_end>width:
        raise ValueError('Longitude range is too large for the data coverage on file: ' + metadata['FILE_PATH'])

    subarray = data[lat_start:lat_end, lon_start:lon_end]
    sublat = []
    sublon = []
    for az, rg in zip(range(lat_start, lat_end + 1), range(lon_start, lon_end + 1)):
        la, lo = coord.radar2geo(az, rg)[0:2]
        sublat.append(la)
        sublon.append(lo)

    return ~np.isnan(subarray) ,sublat, sublon


def find_longitude_degree(ref_lat, lat_step):
    """
    Calculate the longitude step in degrees that corresponds to a given latitude step.

    Parameters:
    ref_lat (float): The reference latitude in degrees.
    lat_step (float): The latitude step in degrees.

    Returns:
    float: The longitude step in degrees that covers the same distance as the latitude step.
    """
    return abs(round(float(lat_step) / math.cos(math.radians(float(ref_lat))), 5))


def find_reference_points_from_subsets(subsets, window_size=3):
    """
    Finds the closest valid reference points in the selected window using subsets.

    Parameters:
        subset1 (tuple): The first subset containing (subdata1, sublat1, sublon1).
        subset2 (tuple, optional): The second subset containing (subdata2, sublat2, sublon2). Defaults to None.
        window_size (int): Size of the window.

    Returns:
        tuple: ref_lalo1 (list) and ref_lalo2 (list or None).
    """
    # Unpack the first subset
    subdata1, sublat1, sublon1 = subsets[0]
    subset2 = subsets[1] if len(subsets) > 1 else None

    # Handle the second subset if provided
    if subset2:
        subdata2, sublat2, sublon2 = subset2
        paired = list(zip(subdata1, subdata2))
    else:
        paired = [(i, None) for i in subdata1]

    valid_indices = []

    # Find valid indices where data is available
    for ind, (i, j) in enumerate(paired):
        if subset2 and np.logical_and(i, j).any():
            valid_indices.append((ind, np.where(np.logical_and(i, j))))
        elif not subset2 and np.any(i):
            valid_indices.append((ind, np.where(i)))

    if not valid_indices:
        raise ValueError("No valid reference points found in the selected window.")

    # Initialize shortest distance tracker
    shortest_distance = window_size * 2 + 1
    ref_lalo1 = None

    # Find the closest valid data point to the center of the window
    for ind, indices in valid_indices:
        distances = np.sqrt((ind - window_size) ** 2 + (indices[0] - window_size) ** 2)
        min_distance_index = np.argmin(distances)
        min_distance = distances[min_distance_index]

        if min_distance < shortest_distance:
            shortest_distance = min_distance
            ref_lalo1 = [sublat1[ind], sublon1[indices[0][min_distance_index]]]

    # Calculate ref_lalo2 if there are two subsets
    ref_lalo2 = ([ref_lalo1[0] + (sublat1[0] - sublat2[0]), ref_lalo1[1] + (sublon1[0] - sublon2[0])] if subset2 else None)

    return ref_lalo1, ref_lalo2


def select_reference_point(out_mskd_file, window_size, ref_lalo):
    """
    Selects a reference point from one or two masked velocity files.

    If only one file is provided, the function selects the nearest valid point.
    If two files are provided, it finds the closest overlapping valid point.

    Parameters:
    - out_mskd_file: list of one or two velocity file paths
    - window_size: integer defining the search window size
    - ref_lalo: list [lat, lon] defining the initial reference point
    """
    num_files = len(out_mskd_file)

    if num_files not in [1, 2]:
        raise ValueError('Function supports either one or two data directories.')

    # Extract the subarray for each dataset (handling one or two cases)
    extracted_data = [
        extract_window(data[0], data[1], ref_lalo[0], ref_lalo[1], window_size)
        for velocity in out_mskd_file
        for data in [readfile.read(velocity)]
    ]

    ref_lalo1, ref_lalo2 = find_reference_points_from_subsets(extracted_data, window_size)

    print('-' * 50)
    print(f"Reference point selected: {ref_lalo1[0]:.4f}, {ref_lalo1[1]:.4f}")
    print('-' * 50)

    return [ref_lalo1, ref_lalo2]


def draw_box(central_lat, central_lon, distance_km = 20, distance_deg = None):
    if not distance_deg:
        # Offsets in degrees conversion
        lat_offset = distance_km / 111  # Approximate conversion from km to degrees latitude
        lon_offset = distance_km / 111  # Approximate conversion from km to degrees longitude

    else:
        lat_offset = distance_deg
        lon_offset = distance_deg

    # Calculate min and max coordinates
    min_lat = central_lat - lat_offset
    max_lat = central_lat + lat_offset
    min_lon = central_lon - lon_offset
    max_lon = central_lon + lon_offset

    region = [min_lon, max_lon, min_lat, max_lat]

    print(f"Min Latitude: {min_lat}, Max Latitude: {max_lat}")
    print(f"Min Longitude: {min_lon}, Max Longitude: {max_lon}\n")

    return region


def calculate_distance(lat_1, lon_1, lat_2, lon_2):
    """
    Calculate the distance between two points on Earth using their longitude and latitude coordinates from degrees.

    Parameters:
    lat_1 (float): Latitude of the first point.
    lon_1 (float): Longitude of the first point.
    lat_2 (float): Latitude of the second point.
    lon_2 (float): Longitude of the second point.

    Returns:
    float: The distance between the two points in kilometers.
    """
    km_per_deg = 111.32 * math.cos(math.radians((lat_1 + lat_2) / 2))
    return (((lat_1 - lat_2)*111)**2 + ((lon_1 - lon_2)*km_per_deg)**2)**0.5


def meters_to_lat_deg(meters):
    """Convert meters to degrees latitude."""
    return meters / 111_000.0


def meters_to_lon_deg(meters, ref_lat):
    """Convert meters to degrees longitude at reference latitude."""
    return meters / (111_000.0 * math.cos(math.radians(ref_lat)))


def expand_bbox(bbox):
    """
    Expands the bounding box to cover a distance of 150 km in both directions.
    The bounding box is defined by the coordinates [min_lon, max_lon, min_lat, max_lat].
    Args:
        bbox (list): A list containing the bounding box coordinates in the
        format [min_lon, max_lon, min_lat, max_lat].
    Returns:
        list: A new bounding box that is expanded by 150 km in both directions.
    """

    min_lon, max_lon, min_lat, max_lat = bbox
    EW = calculate_distance(max_lat, min_lon, min_lat, max_lon)
    NS = calculate_distance(min_lat, min_lon, max_lat, min_lon)

    ratio = EW / NS
    avg_lon = (max_lon + min_lon) / 2
    avg_lat = (max_lat + min_lat) / 2
    dis_lon = 150 / 111  # 150 km in degrees
    dis_lat = dis_lon / ratio
    bbox = [avg_lon - dis_lon, avg_lon + dis_lon, avg_lat - dis_lat, avg_lat + dis_lat]

    return bbox


def parse_polygon(polygon):
    """
    Parses a polygon string retreive from ASF vertex tool and extracts the latitude and longitude coordinates.

    Args:
        polygon (str): The polygon string in the format "POLYGON((lon1 lat1, lon2 lat2, ...))".

    Returns:
        tuple: A tuple containing the latitude and longitude coordinates as lists.
               The latitude list contains the minimum and maximum latitude values.
               The longitude list contains the minimum and maximum longitude values.
    """
    latitude = []
    longitude = []
    pol = polygon.replace("POLYGON((", "").replace("))", "")

    # Split the string into a list of coordinates
    for word in pol.split(','):
        if (float(word.split(' ')[1])) not in latitude:
            latitude.append(float(word.split(' ')[1]))
        if (float(word.split(' ')[0])) not in longitude:
            longitude.append(float(word.split(' ')[0]))

    longitude = [round(min(longitude),2), round(max(longitude),2)]
    latitude = [round(min(latitude),2), round(max(latitude),2)]
    region = [longitude[0], longitude[1], latitude[0], latitude[1]]

    return region


def get_bounding_box(metadata):
    """
    Calculate the bounding box coordinates based on the given metadata.

    Args:
        metadata (dict): A dictionary containing the metadata information.

    Returns:
        tuple: A tuple containing two lists, the first list represents the latitude range and the second list represents the longitude range.
    """
    lat_out = []
    lon_out = []

    length = int(metadata['LENGTH'])
    width = int(metadata['WIDTH'])

    if 'Y_FIRST' in metadata and 'X_FIRST' in metadata:
        for y_i, x_i in zip([0, length], [0, width]):
            lat_i = None if y_i is None else (y_i + 0.5) * float(metadata['Y_STEP']) + float(metadata['Y_FIRST'])
            lon_i = None if x_i is None else (x_i + 0.5) * float(metadata['X_STEP']) + float(metadata['X_FIRST'])
            lat_out.append(lat_i)
            lon_out.append(lon_i)
    else:
        return None, None

    return [min(lat_out), max(lat_out)], [min(lon_out), max(lon_out)]


def draw_vectors(elevation, vertical, horizontal, line):
    v = interpolate(elevation, vertical) if elevation.shape[0]>vertical.shape[0] else vertical
    h = interpolate(elevation, horizontal) if elevation.shape[0]>horizontal.shape[0] else horizontal
    z = interpolate(vertical, elevation) if elevation.shape[0]<vertical.shape[0] else elevation

    #Normalization
    nv = [1 if val > 0 else -1 if val < 0 else 0 for val in v]
    nh = [1 if val > 0 else -1 if val < 0 else 0 for val in h]

    v1 = abs(v)
    h1 = abs(h)

    m = np.nanmax(v1) if np.nanmax(v1) > np.nanmax(h1) else np.nanmax(h1)

    tv = (v1 - 0) / (m - 0)
    th = (h1 - 0) / (m - 0)

    # Matrix times normalized data
    v = nv * tv
    h = nh * th

    x_coords = np.linspace(0, calculate_distance(line[0][0], line[1][0], line[0][1], line[1][1])*1000, len(z))

    return x_coords, v, h, z


def interpolate(x, y):
    len_x = len(x)
    len_y = len(y)

    # Interpolate to match lengths
    if len_x > len_y:
        x_old = np.linspace(0, 1, len_y)
        x_new = np.linspace(0, 1, len_x)
        y_values_interpolated = interp1d(x_old, y, kind='linear')(x_new)
        y = y_values_interpolated

    return y


def unpack_file(file):
    if isinstance(file, (list, tuple)):
        for element in file:
            result = unpack_file(element)
            if result is not None:
                return result
    else:
        return file
    return None


def set_default_section(line, region):
    mid_lat = line if type(line) == float else (max(region[2:4]) + min(region[2:4]))/2
    mid_lon = (max(region[0:2]) + min(region[0:2]))/2

    size = (max(region[0:2]) - min(region[0:2]))*0.25

    latitude = (mid_lat, mid_lat)
    longitude = (mid_lon - size, mid_lon + size)

    return [longitude, latitude]

def plot_point(ax, lat, lon, marker='o', color='black', size=5, alpha=1, zorder=None):
    ax.plot(lon, lat, marker, color=color, markersize=size, alpha=alpha, zorder=zorder)


def latlon_to_utm_zone(lat, lon):
    """
    Return UTM zone number and hemisphere for a lat/lon point.
    """
    lat = float(lat)
    lon = float(lon)
    zone = int((lon + 180) // 6) + 1
    hemisphere = 'north' if lat >= 0 else 'south'
    return zone, hemisphere


def utm_to_latlon(easting, northing, zone, hemisphere=None):
    """
    Convert UTM coordinates (Easting, Northing) to geographic (lat, lon).

    Parameters
    ----------
    easting, northing : scalar or array-like
        UTM coordinates (meters).
    zone : int or str
        UTM zone number (e.g. 12) or string like '12N' / '12S'.
    hemisphere : {'north','south', True/False}, optional
        If given, overrides hemisphere. True/'north' -> northern, False/'south' -> southern.

    Returns
    -------
    lat, lon : tuple
        latitude and longitude (same shape as input).
    """
    # parse zone if passed as '12N' or '12S'
    if isinstance(zone, str):
        zone_str = zone.strip()
        if zone_str[-1].isalpha():
            zone_num = int(zone_str[:-1])
            hemisphere = 'north' if zone_str[-1].upper() >= 'N' else 'south'
        else:
            zone_num = int(zone_str)
    else:
        zone_num = int(zone)

    if hemisphere is None:
        northern = True
    elif isinstance(hemisphere, str):
        northern = hemisphere.lower().startswith('n')
    else:
        northern = bool(hemisphere)

    epsg = 32600 + zone_num if northern else 32700 + zone_num
    transformer = Transformer.from_crs(f"epsg:{epsg}", "epsg:4326", always_xy=True)

    # Transformer.transform expects x,y inputs and returns x',y' (here lon,lat)
    lon, lat = transformer.transform(easting, northing)
    return lat, lon


def convert_to_utm(longitude, latitude):
    """
    Converts latitude and longitude to UTM coordinates.

    Parameters:
        longitude (array-like): Array of longitude values.
        latitude (array-like): Array of latitude values.

    Returns:
        tuple: Arrays of UTM Eastings (x) and Northings (y).
    """
    # Calculate the UTM zone based on the longitude
    utm_zone = int((np.nanmean(longitude) + 180) // 6) + 1

    # Determine the hemisphere based on latitude
    hemisphere = 'north' if np.nanmean(latitude) >= 0 else 'south'

    # Determine the EPSG code based on the UTM zone and hemisphere
    epsg_code = f"326{utm_zone:02d}" if hemisphere == 'north' else f"327{utm_zone:02d}"

    # Create a Transformer object for WGS84 to UTM
    transformer = Transformer.from_crs("epsg:4326", f"epsg:{epsg_code}", always_xy=True)

    # Convert to UTM coordinates (Eastings, Northings)
    x, y = transformer.transform(longitude, latitude)

    return x, y


def are_we_on_slurm_system():
    """Determine whether we are on a SLURM system. Returns
        "no"           : not a SLURM cluster (regular Linux, macOS, etc.)
        "compute_node" : SLURM compute node
        "login_node"  : SLURM login or head/controller node
    """

    # No SLURM binaries → definitely not a SLURM system
    if not (shutil.which("sinfo") or shutil.which("scontrol")):
        return "no"

    # SLURMD_NODENAME is set only on compute nodes
    if "SLURMD_NODENAME" in os.environ:
        return "compute_node"

    # SLURM installed but not a compute node → login/head node
    return "login_node"

def detect_cores():
    """
    Determine number of usable CPU cores.
    - On SLURM compute nodes: use SLURM_CPUS_ON_NODE * 0.8
    - On SLURM head/login nodes: use 2
    - On macOS/Linux use local cpu_count() * 0.8
    """

    slurm_system = are_we_on_slurm_system()

    if slurm_system == "compute_node":
        slurm_cpus = os.environ.get("SLURM_CPUS_ON_NODE")
        n = int(slurm_cpus)
    elif slurm_system == "login_node":
        n = 2
    else:
        n = multiprocessing.cpu_count()       # Local machine (macOS/Linux workstation)

    return max(1, round(n * 0.8))


def parse_global_cmt(soup):
    """
    Extract events from Global CMT HTML soup.

    Returns list of dicts.
    """

    events = []

    # Find all event IDs
    for tag in soup.find_all("b"):

        event_id = tag.text.strip()

        # Skip non-event <b> tags
        if not re.match(r"\d{12}[A-Z]", event_id):
            continue

        # The event info is in the next <pre>
        pre = tag.find_next("pre")
        if not pre:
            continue

        text = pre.get_text()

        # --- Extract location ---
        lat = float(re.search(r"Lat=\s*([-\d\.]+)", text).group(1))
        lon = float(re.search(r"Lon=\s*([-\d\.]+)", text).group(1))
        depth = float(re.search(r"Depth=\s*([-\d\.]+)", text).group(1))

        # --- Extract first fault plane (standard choice) ---
        fp = re.search(
            r"Fault plane:\s*strike=(\d+)\s*dip=(\d+)\s*slip=([-\d]+)",
            text
        )

        strike = float(fp.group(1))
        dip = float(fp.group(2))
        rake = float(fp.group(3))

        events.append({
            "id": event_id,
            "lat": lat,
            "lon": lon,
            "depth": depth,
            "strike": strike,
            "dip": dip,
            "rake": rake,
        })

    return events


def calculate_LOS(incident, azimuth):
    # Calculate LOS components using metadata values
    lose = -np.sin(np.deg2rad(incident)) * np.cos(np.deg2rad(azimuth)-np.pi/2)
    losn = np.sin(np.deg2rad(incident)) * np.sin(np.deg2rad(azimuth)-np.pi/2)
    losz = np.cos(np.deg2rad(incident))


    return lose, losn, losz


def get_opera_output_filename(metadata):
    """Build output filename from OPERA/Dolphin identification metadata."""
    def mget(key, default=None):
        # supports dict metadata and argparse.Namespace(attrs=..., variables=...)
        if isinstance(metadata, dict):
            return metadata.get(key, default)
        if hasattr(metadata, "attrs") and key in metadata.attrs:
            return metadata.attrs.get(key, default)
        if hasattr(metadata, "variables") and key in metadata.variables:
            return metadata.variables.get(key, default)
        if hasattr(metadata, key):
            return getattr(metadata, key)
        return default

    def parse_ymd(value):
        if not value:
            return "00000000"
        s = str(value).strip()
        for fmt in (
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
        ):
            try:
                return datetime.strptime(s, fmt).strftime("%Y%m%d")
            except ValueError:
                pass
        # fallback for strings like "2017-01-07T04:30:28.815125Z"
        return s[:10].replace("-", "")

    direction = metadata.orbit_pass_direction if hasattr(metadata, "orbit_pass_direction") else None
    if direction is not None:
        direction = str(direction).strip().upper()

    sat_raw = mget("source_data_satellite_names", mget("mission", "OPERA"))
    sat_str = str(sat_raw).upper().replace(" ", "") if sat_raw is not None else ""

    if "S1A" in sat_str or "S1B" in sat_str:
        sat = "S1"
    else:
        sat = str(sat_raw).split(",")[0].strip() if sat_raw else "OPERA"

    relorb = f"{int(mget('relative_orbit', mget('track_number', 0))):03d}"
    relorb2 = f"{int(mget('relative_orbit_second', mget('frame_id', 0))):05d}"

    method_str = str(mget("post_processing_method", "opera")).lower()

    date1 = parse_ymd(
        mget("first_date", mget("reference_datetime", mget("reference_zero_doppler_start_time")))
    )
    date2 = parse_ymd(
        mget("last_date", mget("secondary_datetime", mget("secondary_zero_doppler_start_time")))
    )

    update_flag = str(mget("cfg.mintpy.save.hdfEos5.update", "")).lower() == "yes"
    if update_flag:
        date2 = "XXXXXXXX"

    direction_val = direction or mget("orbit_pass_direction", None)
    if direction_val:
        direction_upper = str(direction_val).strip().upper()
        if "ASC" in direction_upper:
            direction_val = "asc"
        elif "DES" in direction_upper:
            direction_val = "desc"
        else:
            direction_val = str(direction_val).strip().lower()

    if direction_val:
        out_name = f"{sat}_{direction_val}_{relorb}_{relorb2}_{method_str}_{date1}_{date2}.he5"
    else:
        out_name = f"{sat}_{relorb}_{relorb2}_{method_str}_{date1}_{date2}.he5"

    fbase, fext = os.path.splitext(out_name)
    polygon_str = mget("data_footprint", mget("bounding_polygon", None))

    if polygon_str:
        try:
            sub = polygon_corners_string(polygon_str)
            out_name = f"{fbase}_{sub}{fext}"
        except Exception:
            pass

    return out_name


def polygon_corners_string(polygon_str: str) -> str:
    """
    Return corners from the polygon as S0081W09112_S0081W09130_S0100W09130_S0100W09112
    """

    def fmt_lat(lat: float) -> str:
        val = int(round(abs(lat) * 100))              # keep 2 decimals
        return f"{'N' if lat >= 0 else 'S'}{val:04d}" # 2 deg digits + 2 decimals

    def fmt_lon(lon: float) -> str:
        val = int(round(abs(lon) * 100))
        return f"{'E' if lon >= 0 else 'W'}{val:05d}" # 3 deg digits + 2 decimals

    lon_min, lon_max, lat_min, lat_max = parse_polygon(polygon_str)
    # CCW starting at SW: SW, NW, NE, SE
    corners = [
        (lat_min, lon_min),  # SW
        (lat_max, lon_min),  # NW
        (lat_max, lon_max),  # NE
        (lat_min, lon_max),  # SE
    ]
    parts = [f"{fmt_lat(lat)}{fmt_lon(lon)}" for (lat, lon) in corners]
    return "_".join(parts)