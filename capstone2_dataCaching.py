import os
import h5py
import pandas as pd
import cv2
import numpy as np
from numpy.fft import fftshift, fft
from scipy.signal import lfilter, firwin, resample
from ultralytics import YOLO
import re
import torch
import hashlib
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging
import warnings


def min_max_norm(data):
    out = (data - np.min(data)) / (np.max(data) - np.min(data))
    return np.array(out, dtype=np.float32)

class PPG:
    '''
    Get PPG signal after BPF within 0.1 - 3Hz, resample
    Raw shape: (15 300,)
    Output shape: (1200,)
    '''
    def __init__(self, band_pass=[0.1, 3]):
        self.low_pass = band_pass[0]
        self.high_pass = band_pass[1]

    def load_data(self, ppg_path):
        return self.filter_ppg(ppg_path)
    
    def filter_ppg(self, ppg_path):
        ppg_raw = np.array(pd.read_csv(ppg_path))[:, 0]
        fs = ppg_raw.shape[0] / 60
        ppg_bpf = self.bandpass_filter(data=ppg_raw, fs=fs)
        ppg_bpf = min_max_norm(ppg_bpf)
        ppg = resample(ppg_bpf, 1200)
        return ppg
    
    def bandpass_filter(self, data, fs, order=32):
        nyq = 0.5 * fs
        fl = self.low_pass / nyq
        fh = self.high_pass / nyq
        b = firwin(order+1, [fl, fh], window = ('gaussian', order/5), pass_zero = False)
        filtered_data = lfilter(b, 1.0, data-np.mean(data))
        return filtered_data
    

class RGB:
    '''
    Get RGB images of faces extracted by YoloV11, resize to 80x80, resample
    Return None if no Face detected in the first 10 frames
    Raw shape: (1800, 80, 80, 3)
    Output shape: (1200, 3, 80, 80)
    '''
    def __init__(self, size=(80, 80), model_path='../yolov11l-face.pt'):
        self.size = size
        self.model = YOLO(model_path)
        self.bbox = None

    def load_data(self, rgb_path):
        return self.extract_face(rgb_path)
    
    def extract_face(self, rgb_path):
        cap = cv2.VideoCapture(rgb_path)
        if not cap.isOpened():
            print(f"[Error] Cannot open video: {rgb_path}")
            return None
        if not self.detect_initial_face(cap):
            print(f"[Warning] No face detected in {rgb_path}")
            cap.release()
            return None

        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(total_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            face_frame = self.extract_and_resize_face(frame)
            if face_frame is not None:
                frames.append(face_frame)
        cap.release()
        if frames:
            frames = np.array(frames) / 255.
            frames = np.transpose(frames, (0, 3, 1, 2))  # channel-first
            rgb = resample(frames, 1200)
            if rgb.shape[-1] == 3:
                rgb = np.transpose(rgb, (0, 3, 1, 2))
            return rgb
        else:
            return None

    def detect_initial_face(self, cap, max_attempts=12):
        for i in range(max_attempts):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model(frame_rgb, verbose=False)
            boxes = results[0].boxes
            if len(boxes.xyxy) > 0:
                self.bbox = tuple(map(int, boxes.xyxy[0]))
                # return True
            else:
                self.bbox = (200, 100, 440, 380)
        # return False
        return True

    def extract_and_resize_face(self, frame):
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x1, y1, x2, y2 = self.bbox
            face = rgb[y1:y2, x1:x2]
            face = cv2.resize(face, self.size)
            return face
        except Exception as e:
            print(f"[Error] Face extraction failed: {e}")
            return None


class IRUWB:
    '''
    Get Novelda or UMAIN raw signal, resample
    Raw shape: Novelda (1200, 406), UMAIN (2670, 149)
    Output shape: Novelda (1200, 90), UMAIN (1200, 30)
    '''
    def __init__(self, is_novelda: bool):
        self.D = 45 if is_novelda else 15  # 30cm around person location

    def load_data(self, uwb_path):
        return self.locate_person(uwb_path)
    
    def locate_person(self, uwb_path):
        uwb_raw = np.array(pd.read_csv(uwb_path))
        L = uwb_raw.shape[1]
        uwb_remove_clutter, max_std_idx = self.remov_clutter(uwb_raw, window=20)
        ids, idn = self.limit_range(max_std_idx, L)
        uwb_person = uwb_remove_clutter[:,ids:idn]
        uwb_person = min_max_norm(uwb_person)
        uwb_person = resample(uwb_person, 1200)
        return uwb_person
    
    def remov_clutter(self, data, window):
        avg = self.simple_mov_avg(data, window)
        clutter_removal = data - avg
        std = np.std(clutter_removal[window//2:-window//2], axis = 0)
        max_std_index = np.argmax(std)
        return clutter_removal, max_std_index
    
    def simple_mov_avg(self, data, window, axis=1):
        result = np.zeros(data.shape)
        if axis == 0: data = np.transpose(data)
        for i in range(data.shape[1]):
            result[:,i] = np.convolve(data[:,i], np.ones(window), 'same')
            result[:,i] /= window
        return result

    def limit_range(self, max_std_idx, L):
        if max_std_idx - self.D < 0:   ids = 0; idn = ids + 2*self.D
        elif max_std_idx + self.D > L: idn = L; ids = idn - 2*self.D
        else: ids = max_std_idx-self.D; idn = max_std_idx+self.D
        return ids, idn


class FMCW:
    '''
    Get AWR1243 raw signal, resample
    Raw shape: (1200, 8, 128, 64)
    Output shape: (1200, 8, 20, 128)
    '''
    def __init__(self):
        self.Ns = 64
        self.Nc = 128
        self.win1D_Ns = np.blackman(self.Ns)
        self.win1D_Nc = np.hanning(self.Nc)
        self.processing = PROCESSING()

    def load_data(self, fmcw_path):
        return self.locate_person(fmcw_path)
    
    def locate_person(self, fmcw_path):
        hf = h5py.File(fmcw_path, 'r')
        fmcw_fft2d = []
        for frame in range(len(hf.keys())):
            X = np.array(hf.get(str(frame)))
            data = self.processing.pre_processing(adcData=X, fft_2D=True)
            fmcw_fft2d.append(data)

        fmcw_fft2d = np.array(fmcw_fft2d)
        fmcw_fft2d = fmcw_fft2d.reshape(fmcw_fft2d.shape[0], 8, 64, 128)
        fmcw_fft2d = fmcw_fft2d[:, :, 30:50, :]
        fmcw_fft2d = min_max_norm(fmcw_fft2d)
        fmcw = resample(fmcw_fft2d, 1200)
        return fmcw
    
class _FFT_:
    """ Performed Discrete Fast Fourier Transform
    """
    def __init__(
            self,
            Nc: int,    ### No. of Chirp Loops
            Ns: int     ### Number ADC samples
            ):           
        self.adc_bit = 16
        self.Ns = Ns
        self.Nc = Nc
        self.Nt = 3                          ## Number of transmit antennas
        self.Nr = 4                          ## Number of received antennas
        self.vir_an = self.Nt * self.Nr 
        self.num_angle_bins = Nc
        self.win1D_Ns = np.blackman(self.Ns) ## Recommend using Blackman window
        self.win1D_Nc = np.hanning(self.Nc)  ## Recommend using Hanning window
        
        self.micro = np.ones((40, 4, 2, 40))
    # RANGE PROFILE
    def fft_1D(self, adc_data):
        """
        Perform 1D FFT on complex-format ADC data.
        Args:
            adc_data (ndarray): [Nr, Nc, Ns] Format raw data in frame.
        Returns:
            [Nr, Nc, Ns] (ndarray): Range bin data in dB
        """        
        windowing2D = np.multiply(adc_data-np.mean(adc_data), self.win1D_Ns)
        out_fft1D   = fft(windowing2D, axis = 2)
        fft_shift = fftshift(out_fft1D, axes=(2,))
        # fft_shift = np.abs(fftshift(out_fft1D, axes=(2,)))
        # out_dB = 20*np.log10(fft_shift)
        
        return fft_shift
    
    # DOPPLER FFT RANGE-VELOCITY PROFILE
    def fft_2D(self, adc_data, win_1D_fuc = True, win_2D_fuc = True):
        """
        Perform 2D FFT on complex-format 1D FFT .

        Parameters
        ----------
        adc_data : (ndarray): [Nr, Nc, Ns] Format raw data in frame.
        win_1D_fuc : bool, The default is False. The window function samples
        win_2D_fuc : bool, The default is False. The window function chirps

        Returns
        -------
        TYPE
            output FFT-2D [Nr, IQ, Ns, Nc]

        """
        #% Fast-time Processing (across samples)
        windowing1D = np.multiply(adc_data-np.mean(adc_data), self.win1D_Ns)
        if win_1D_fuc: out_fft1D = fft(windowing1D, axis = 2)
        else: out_fft1D = fft(adc_data, axis = 2)
        #% Slow-time Processing (across chirps)
        windowing2D = np.multiply(out_fft1D.transpose(0, 2, 1), self.win1D_Nc)
        if win_2D_fuc: out_fft2D = fft(windowing2D, axis = 2)
        else: out_fft2D = fft(out_fft1D, axis = 1).transpose(0, 2, 1)
        fft_shift = fftshift(out_fft2D) + 1e-9

        return np.array([[fft_shift[0].real, fft_shift[0].imag],
                         [fft_shift[1].real, fft_shift[1].imag],
                         [fft_shift[2].real, fft_shift[2].imag],
                         [fft_shift[3].real, fft_shift[3].imag]],
                        dtype = np.float32)
    
    # Static clutter removal
    def MTI(self, data):
        """
        Once the active chirp time of the frame is complete, the interframe
        processing can begin, starting with static clutter removal.
        1D FFT data is averaged across all chirps for a single Virtual Rx antenna.
        This average is then subtracted from each chirp from the Virtual Rx antenna.
        This cleanly removes the static information from the signal,
        leaving only the signals returned from moving objects.        

        Parameters
        ----------
        data : (complex64) FFT - 1D output.

        Returns
        -------
        None.
        """
        Xnr = (1/(self.Nc)) * np.sum(data, axis = 1, keepdims=True)
        Xncr= data - Xnr
        
        return Xncr

class PROCESSING:
    def __init__(self):           
        self.Ns = 64
        self.Nc = 128
        self.dsp = _FFT_(self.Nc, self.Ns)
        self.micro = np.ones((40, 4, 2, 40))
        
    def pre_processing(self, adcData, fft_1D = False, fft_2D = False):
        adcData = np.reshape( adcData, (8, self.Nc * self.Ns), order = 'F')
        adcData = adcData[[0, 1, 2, 3], :] + 1j * adcData[[4, 5, 6, 7], :]
        adcData = np.array([
                            np.reshape(adcData[0], (self.Nc, self.Ns)),
                            np.reshape(adcData[1], (self.Nc, self.Ns)),
                            np.reshape(adcData[2], (self.Nc, self.Ns)),
                            np.reshape(adcData[3], (self.Nc, self.Ns))
                            ])
        
        if fft_1D: return self.dsp.fft_1D(adcData)
        if fft_2D: return self.dsp.fft_2D(adcData)
        
        return adcData   
    
    def gen_micro_dopler(self, frame):
        data = self.pre_processing(np.array([frame]), fft=True)
        fft_cube = np.expand_dims(data[:, :, 33, 44:84], axis=0)
        self.micro = np.concatenate((self.micro, fft_cube), axis=0)
        self.micro = self.micro[-40:, :, :, :]
        
        return self.micro
    
    def get_raw(self,frame):
        return self.pre_processing(np.array([frame]), fft=False)
    
    def gen_dopler(self,frame):
        return self.pre_processing(np.array([frame]), fft=True)



class MultimodalHeartbeatDataset(Dataset):
    """
    Custom PyTorch Dataset for multimodal heartbeat data with caching strategy.
    Handles 5 sensors: PPG, Camera (RGB), FMCW Radar, IR UWB Novelda, IR UWB Umain
    """
    
    def __init__(self, 
                 dataset_dir: str, 
                 cache_dir: str, 
                 split: str,
                 ranges: List[str],
                 scenarios: List[str],
                 sensor_types: Dict[str, str],
                 train_volunteers: List[str],
                 test_volunteers: List[str]):
        """
        Initialize the dataset.
        
        Args:
            dataset_dir: Path to the main dataset directory
            cache_dir: Path to cache directory for preprocessed tensors
            split: 'train', 'valid', or 'test'
            ranges: List of range values
            scenarios: List of scenario types
            sensor_types: Dict mapping sensor names to identifiers
            train_volunteers: List of volunteer names for training (15 volunteers)
            test_volunteers: List of volunteer names for testing (2 volunteers)
        """
        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.ranges = ranges
        self.scenarios = scenarios
        self.sensor_types = sensor_types
        
        # Load data setup
        self.load_ppg = PPG()
        self.load_rgb = RGB()
        self.load_novelda = IRUWB(is_novelda=True)
        self.load_umain = IRUWB(is_novelda=False)
        self.load_fmcw = FMCW()

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all volunteers
        all_volunteers = [d.name for d in self.dataset_dir.iterdir() if d.is_dir()]
        
        # Default split if not provided
        if train_volunteers is None:
            train_volunteers = all_volunteers[:15]
        if test_volunteers is None:
            test_volunteers = all_volunteers[15:17]
            
        self.train_volunteers = train_volunteers
        self.test_volunteers = test_volunteers
        
        # Determine volunteers for current split
        if split == 'train':
            self.volunteers = train_volunteers
            self.use_repeats = [1, 2, 3, 4]  # repeat1 to repeat4
        elif split == 'valid':
            self.volunteers = train_volunteers
            self.use_repeats = [5]  # only repeat5
        elif split == 'test':
            self.volunteers = test_volunteers
            self.use_repeats = [1, 2, 3, 4, 5]  # all repeats
        else:
            raise ValueError("Split must be 'train', 'valid', or 'test'")
        
        # Build file index
        self.file_groups = self._build_file_index()
        # Validate files and remove corrupted ones
        self._validate_and_clean_files()

        self.logger.info(f"Dataset initialized: {len(self.file_groups)} window samples in {split} split")
        self.logger.info(f"This represents {len(self.file_groups) // 25} unique files with 25 windows each")
        
    def _build_file_index(self) -> List[Dict]:
        """Build index of file groups with window indices (one entry per window)"""
        file_groups = []
        
        for volunteer in self.volunteers:
            volunteer_dir = self.dataset_dir / volunteer
            if not volunteer_dir.exists():
                self.logger.warning(f"Volunteer directory not found: {volunteer_dir}")
                continue
                
            # Get all files for this volunteer
            all_files = list(volunteer_dir.glob("*"))
            
            # Group files by scenario and repeat
            scenario_groups = {}
            
            for file_path in all_files:
                parsed = self._parse_filename(file_path.name)
                if parsed is None:
                    continue
                    
                volunteer_name, range_val, scenario, repeat, sensor_type = parsed
                
                # Filter by ranges, scenarios, and repeats
                if (range_val in self.ranges and 
                    scenario in self.scenarios and 
                    repeat in self.use_repeats):
                    
                    key = (volunteer_name, range_val, scenario, repeat)
                    if key not in scenario_groups:
                        scenario_groups[key] = {}
                    scenario_groups[key][sensor_type] = file_path
            
            # Only keep groups that have all required sensors and create window indices
            required_sensors = set(self.sensor_types.keys())
            for key, sensor_files in scenario_groups.items():
                available_sensors = set(sensor_files.keys())
                if required_sensors.issubset(available_sensors):
                    volunteer_name, range_val, scenario, repeat = key
                    
                    # Create entries for each window (0-24, total 25 windows)
                    for window_idx in range(25):
                        file_groups.append({
                            'volunteer': volunteer_name,
                            'range': range_val,
                            'scenario': scenario,
                            'repeat': repeat,
                            'window_idx': window_idx,
                            'files': sensor_files,
                            'cache_key': self._generate_cache_key(key)  # Same cache key for all windows from same file
                        })
                else:
                    missing = required_sensors - available_sensors
                    self.logger.warning(f"Missing sensors {missing} for {key}")
        
        return file_groups

    def _parse_filename(self, filename: str) -> Optional[Tuple]:
        """
        Parse filename to extract components.
        Expected format: {volunteer}_{scenario}_{range}_{other_info}_repeat{N}_{sensor_info}.{ext}
        """
        # Remove extension
        name_without_ext = os.path.splitext(filename)[0]
        
        # Look for repeat pattern
        repeat_match = re.search(r'repeat(\d+)', name_without_ext)
        if not repeat_match:
            return None
        repeat_num = int(repeat_match.group(1))
        
        # Split by underscore
        parts = name_without_ext.split('_')
        
        if len(parts) < 4:
            return None
            
        volunteer = parts[0]
        range_val = parts[2]
        scenario = parts[3]
        
        # Determine sensor type based on filename patterns
        sensor_type = None
        filename_lower = filename.lower()
        
        if 'rgb.avi' in filename_lower:
            sensor_type = 'rgb'
        elif 'dca' in filename_lower and filename.endswith('.hdf5'):
            sensor_type = 'fmcw'
        elif 'novelda' in filename_lower and filename.endswith('.csv'):
            sensor_type = 'novelda'
        elif 'umain' in filename_lower and filename.endswith('.csv'):
            sensor_type = 'umain'
        elif 'ppg' in filename_lower and filename.endswith('.csv'):
            sensor_type = 'ppg'
        
        if sensor_type is None:
            return None
            
        return volunteer, range_val, scenario, repeat_num, sensor_type
    
    def _validate_file(self, file_path: Path, sensor_type: str) -> bool:
        """
        Validate if a file can be read without errors.
        
        Args:
            file_path: Path to the file to validate
            sensor_type: Type of sensor ('rgb', 'fmcw', 'novelda', 'umain', 'ppg')
            
        Returns:
            True if file is valid, False otherwise
        """
        try:
            if not file_path.exists():
                return False
                
            # Suppress warnings during validation
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                if sensor_type == 'rgb':
                    # Validate AVI file
                    cap = cv2.VideoCapture(str(file_path))
                    if not cap.isOpened():
                        return False
                    
                    # Try to read first frame
                    ret, frame = cap.read()
                    cap.release()
                    if not ret or frame is None:
                        return False
                        
                elif sensor_type == 'fmcw':
                    # Validate HDF5 file
                    with h5py.File(file_path, 'r') as f:
                        # Try to access the file structure
                        keys = list(f.keys())
                        if len(keys) == 0:
                            return False
                        # Try to read a small portion of data
                        first_key = keys[0]
                        data = f[first_key]
                        if hasattr(data, 'shape') and len(data.shape) > 0:
                            # Try to read first few elements
                            _ = data[0] if data.shape[0] > 0 else None
                            
                elif sensor_type in ['novelda', 'umain', 'ppg']:
                    # Validate CSV file
                    df = pd.read_csv(file_path, nrows=5)  # Read only first 5 rows for validation
                    if len(df) == 0:
                        return False
                return True
            
        except Exception as e:
            self.logger.warning(f"File validation failed for {file_path}: {str(e)}")
            return False
        
    def _validate_and_clean_files(self):
        """
        Validate all files and remove file groups with any corrupted sensor files.
        """
        valid_file_groups = []
        corrupted_files = set()
        
        # Group file_groups by their base file identifier (without window_idx)
        file_group_map = {}
        for file_group in self.file_groups:
            base_key = (file_group['volunteer'], file_group['range'], 
                       file_group['scenario'], file_group['repeat'])
            if base_key not in file_group_map:
                file_group_map[base_key] = []
            file_group_map[base_key].append(file_group)
        
        # Validate each unique file set
        for base_key, file_groups in file_group_map.items():
            # All file_groups in this list share the same sensor files
            sample_file_group = file_groups[0]
            all_files_valid = True
            
            # Check each sensor file
            for sensor_type, file_path in sample_file_group['files'].items():
                if not self._validate_file(file_path, sensor_type):
                    all_files_valid = False
                    corrupted_files.add(str(file_path))
                    self.logger.warning(f"Corrupted file detected: {file_path}")
                    break
            
            # If all sensor files are valid, keep all windows for this file group
            if all_files_valid:
                valid_file_groups.extend(file_groups)
            else:
                # Log which files are being removed
                volunteer, range_val, scenario, repeat = base_key
                self.logger.warning(f"Removing all windows for corrupted file group: "
                                  f"{volunteer}_{range_val}_{scenario}_repeat{repeat}")
        
        # Update file_groups with only valid ones
        original_count = len(self.file_groups)
        self.file_groups = valid_file_groups
        removed_count = original_count - len(self.file_groups)
        
        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} window samples due to corrupted files")
            self.logger.info(f"Removed {removed_count // 25} unique file groups")
            self.logger.info(f"Corrupted files: {corrupted_files}")
        else:
            self.logger.info("All files passed validation")
    
    def _generate_cache_key(self, key: Tuple) -> str:
        """Generate unique cache key for a file group"""
        key_str = "_".join(map(str, key))
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str, sensor_type: str) -> Path:
        """Get cache file path for a specific sensor"""
        return self.cache_dir / f"{cache_key}_{sensor_type}.pt"
    
    def _validate_file_before_processing(self, file_path: Path, sensor_type: str) -> bool:
        """
        Validate file before processing - more thorough check than initial validation.
        This is called right before preprocessing to catch any runtime errors.
        """
        try:
            if sensor_type == 'rgb':
                cap = cv2.VideoCapture(str(file_path))
                if not cap.isOpened():
                    return False
                
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count <= 0:
                    cap.release()
                    return False
                    
                # Try to read a few frames throughout the video
                test_frames = [0, frame_count // 2, frame_count - 1] if frame_count > 2 else [0]
                for frame_idx in test_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        cap.release()
                        return False
                        
                cap.release()
                
            elif sensor_type == 'fmcw':
                with h5py.File(file_path, 'r') as f:
                    # Try to read actual data
                    keys = list(f.keys())
                    if len(keys) == 0:
                        return False
                    for key in keys:
                        data = f[key]
                        if hasattr(data, 'shape') and len(data.shape) > 0:
                            # Try to read first and last elements
                            try:
                                _ = data[0]
                                if data.shape[0] > 1:
                                    _ = data[-1]
                            except:
                                return False
                                
            elif sensor_type in ['novelda', 'umain', 'ppg']:
                df = pd.read_csv(file_path)
                if len(df) == 0:
                    return False
                # Check if we can access the data
                _ = df.iloc[0]
                if len(df) > 1:
                    _ = df.iloc[-1]
            return True
        
        except Exception as e:
            self.logger.warning(f"File validation before processing failed for {file_path}: {str(e)}")
            return False
    
    def _load_and_preprocess_sensor(self, file_path: Path, sensor_type: str) -> Optional[torch.Tensor]:
        """
        Load and preprocess data from a single sensor file.
        This returns the FULL preprocessed file data (all 25 windows worth).
        Window extrscenario happens in __getitem__.
        
        Returns:
            torch.Tensor if successful, None if file is corrupted or fails to load
        """
        # Validate file before processing
        if not self._validate_file_before_processing(file_path, sensor_type):
            self.logger.error(f"File failed validation before processing: {file_path}")
            return None

        try:
            if sensor_type == 'rgb':
                return self._preprocess_rgb(file_path)
            elif sensor_type == 'fmcw':
                return self._preprocess_fmcw(file_path)
            elif sensor_type == 'novelda':
                return self._preprocess_novelda(file_path)
            elif sensor_type == 'umain':
                return self._preprocess_umain(file_path)
            elif sensor_type == 'ppg':
                return self._preprocess_ppg(file_path)
            else:
                raise ValueError(f"Unknown sensor type: {sensor_type}")
        except Exception as e:
            self.logger.error(f"Failed to load/preprocess {sensor_type} file {file_path}: {e}")
            return None
    
    def _extract_window(self, full_data: torch.Tensor, window_idx: int, sensor_type: str) -> torch.Tensor:
        """
        Extract a specific window from the full preprocessed data.
        
        Args:
            full_data: Full preprocessed sensor data (1200 frames)
            window_idx: Window index (0-24)
            sensor_type: Type of sensor for proper indexing
            
        Returns:
            Windowed data with 100 frames
        """
        # Window parameters: 100 frames per window, 45 frames stride
        start_frame = window_idx * 45
        end_frame = start_frame + 100
        
        if sensor_type == 'rgb':
            # Shape: (1200, 3, 80, 80) -> (100, 3, 80, 80)
            return full_data[start_frame:end_frame]
        elif sensor_type == 'fmcw':
            # Shape: (1200, 8, 20, 128) -> (100, 8, 20, 128)
            return full_data[start_frame:end_frame]
        elif sensor_type in ['novelda', 'umain', 'ppg']:
            # Shape: (1200, N) -> (100, N) or (1200,) -> (100,)
            return full_data[start_frame:end_frame]
        else:
            raise ValueError(f"Unknown sensor type: {sensor_type}")
    
    # def _resample(self, data):
    #     return resample(data, 1200)

    def _preprocess_rgb(self, file_path: Path) -> torch.Tensor:
        """
        Output shape: (1200, 3, 80, 80) - full file data
        """
        data = self.load_rgb.load_data(file_path)
        return torch.from_numpy(data).float()
    
    def _preprocess_ppg(self, file_path: Path) -> torch.Tensor:
        """
        Output shape: (1200,) - full file data
        """
        data = self.load_ppg.load_data(file_path)
        return torch.from_numpy(data).float()
    
    def _preprocess_fmcw(self, file_path: Path) -> torch.Tensor:
        """
        Output shape: (1200, 8, 20, 128) - full file data
        """
        data = self.load_fmcw.load_data(file_path)
        return torch.from_numpy(data).float()
    
    def _preprocess_novelda(self, file_path: Path) -> torch.Tensor:
        """
        Output shape: (1200, 90) - full file data
        """
        data = self.load_novelda.load_data(file_path)
        return torch.from_numpy(data).float()
    
    def _preprocess_umain(self, file_path: Path) -> torch.Tensor:
        """
        Output shape: (1200, 30) - full file data
        """
        data = self.load_umain.load_data(file_path)
        return torch.from_numpy(data).float()
    
    def _load_cached_tensor(self, cache_path: Path) -> Optional[torch.Tensor]:
        """Load tensor from cache if it exists and is valid"""
        try:
            if cache_path.exists():
                return torch.load(cache_path, map_location='cpu')
        except Exception as e:
            self.logger.warning(f"Failed to load cache {cache_path}: {e}")
        return None
    
    def _save_tensor_to_cache(self, tensor: torch.Tensor, cache_path: Path):
        """Save tensor to cache"""
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(tensor, cache_path)
        except Exception as e:
            self.logger.warning(f"Failed to save cache {cache_path}: {e}")
    
    def __len__(self) -> int:
        return len(self.file_groups)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single window sample from the dataset.
        
        Returns:
            Dict containing:
                - 'rgb': RGB tensor (100, 3, 80, 80)
                - 'fmcw': FMCW tensor (100, 8, 20, 128)
                - 'novelda': Novelda tensor (100, 90)
                - 'umain': Umain tensor (100, 30)
                - 'ppg': PPG tensor (100,) - ground truth
                - 'metadata': Dict with volunteer, range, scenario, repeat, window_idx info
        """
        if idx >= len(self.file_groups):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.file_groups)}")
        
        file_group = self.file_groups[idx]
        cache_key = file_group['cache_key']
        window_idx = file_group['window_idx']
        
        # Load full preprocessed data for each sensor (with caching)
        full_sensor_data = {}
        failed_sensors = []
        
        for sensor_type in self.sensor_types.keys():
            # Check cache first
            cache_path = self._get_cache_path(cache_key, sensor_type)
            cached_tensor = self._load_cached_tensor(cache_path)
            
            if cached_tensor is not None:
                full_sensor_data[sensor_type] = cached_tensor
            else:
                # Load and preprocess from raw file
                file_path = file_group['files'][sensor_type]
                full_tensor = self._load_and_preprocess_sensor(file_path, sensor_type)
                
                if full_tensor is None:
                    failed_sensors.append(sensor_type)
                    self.logger.error(f"Failed to load sensor {sensor_type} for index {idx}")
                    continue
                
                # Cache the full preprocessed tensor
                self._save_tensor_to_cache(full_tensor, cache_path)
                full_sensor_data[sensor_type] = full_tensor
        
        # If any sensor failed to load, raise an error
        if failed_sensors:
            raise RuntimeError(f"Failed to load sensors {failed_sensors} for sample {idx}. "
                             f"File group: {file_group['volunteer']}_{file_group['range']}_"
                             f"{file_group['scenario']}_repeat{file_group['repeat']}")
        
        # Extract the specific window from each sensor's full data
        windowed_data = {}
        for sensor_type, full_data in full_sensor_data.items():
            try:
                windowed_data[sensor_type] = self._extract_window(full_data, window_idx, sensor_type)
            except Exception as e:
                self.logger.error(f"Failed to extract window {window_idx} from {sensor_type}: {str(e)}")
                raise RuntimeError(f"Failed to extract window {window_idx} from {sensor_type} for sample {idx}")
        
        # Add metadata including window index
        windowed_data['metadata'] = {
            'volunteer': file_group['volunteer'],
            'range': file_group['range'],
            'scenario': file_group['scenario'],
            'repeat': file_group['repeat'],
            'window_idx': window_idx
        }
        
        return windowed_data
    
    def get_sample_info(self, idx: int) -> Dict:
        """Get metadata information for a sample without loading the actual data"""
        if idx >= len(self.file_groups):
            raise IndexError(f"Index {idx} out of range")
        return self.file_groups[idx]
    
    def get_file_groups_count(self) -> int:
        """Get the number of unique files (each file has 25 windows)"""
        return len(self.file_groups) // 25
    
    def get_windows_for_file(self, volunteer: str, range_val: str, scenario: str, repeat: int) -> List[int]:
        """Get all window indices for a specific file"""
        indices = []
        for i, file_group in enumerate(self.file_groups):
            if (file_group['volunteer'] == volunteer and 
                file_group['range'] == range_val and
                file_group['scenario'] == scenario and
                file_group['repeat'] == repeat):
                indices.append(i)
        return indices
    
    def validate_dataset_integrity(self) -> Dict[str, int]:
        """
        Validate the entire dataset and return statistics.
        
        Returns:
            Dict with validation statistics
        """
        stats = {
            'total_files': 0,
            'valid_files': 0,
            'corrupted_files': 0,
            'corrupted_file_paths': []
        }
        
        # Group by unique files
        unique_files = {}
        for file_group in self.file_groups:
            key = (file_group['volunteer'], file_group['range'], 
                   file_group['scenario'], file_group['repeat'])
            if key not in unique_files:
                unique_files[key] = file_group['files']
        
        stats['total_files'] = len(unique_files)
        
        for key, files in unique_files.items():
            all_valid = True
            for sensor_type, file_path in files.items():
                if not self._validate_file(file_path, sensor_type):
                    all_valid = False
                    stats['corrupted_file_paths'].append(str(file_path))
                    
            if all_valid:
                stats['valid_files'] += 1
            else:
                stats['corrupted_files'] += 1
        return stats
    
    def clear_cache(self):
        """Clear all cached files"""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Cache cleared")
    
    def get_cache_size(self) -> int:
        """Get total size of cache in bytes"""
        total_size = 0
        for cache_file in self.cache_dir.rglob("*.pt"):
            total_size += cache_file.stat().st_size
        return total_size 
