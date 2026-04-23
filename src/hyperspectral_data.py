""" 
This module provides the basic framework for loading hyperspectral data
from '.hdr' and '.mat' formats. Additionally, it supports loading associated mask files,
flattening the data for downstream processing (e.g., classification), and normalizing.

Supported normalization methods:
    - Unit
    - Min-Max
    - Z-Score
""" 

from spectral import open_image
from PIL import Image
import scipy.io
import numpy as np

class HyperspectralData():
    def __init__(self, data_path, mask_path=None, data_format='mat', normalize=None):
        """
        Initialize the HyperspectralData object by loading the data 
        with an optional a mask and normalization method.

        Args:
            data_path (str): Path to the hyperspectral data file.
            mask_path (str, optional): Path to the mask file.
            data_format (str): Format of the data file ('hdr' or 'mat').
            normalize(str, optional): Normalization method ('zscore', 'minmax', 'unit')
        """
         
        self.data_path = data_path
        self.mask_path = mask_path
        self.data_format = data_format.lower()

        if self.data_format == 'hdr':
            self.data = self._load_hdr()
        elif self.data_format == 'mat':
            self.data = self._load_mat()
        else:
            raise ValueError("Unsupported Data Format. Use 'hdr' or 'mat'.")
        
        self.mask = self._load_mask() if self.mask_path else None

        if normalize is not None:
            self.normalize(method=normalize)

    def _load_hdr(self):
        """
        Load a hyperspectral image from an ENVI .hdr file.

        Returns:
            np.ndarray: The loaded hyperspectral data cube.
        """
        return np.asarray(open_image(self.data_path).load(), dtype=np.float32)

    def _load_mat(self):
        """
        Load a hyperspectral image from a MATLAB .mat file.
        Assumes there is exactly one data variable.

        Returns:
            np.ndarray: The loaded hyperspectral data cube.
        """
        mat = scipy.io.loadmat(self.data_path)
        data_keys = [k for k in mat.keys() if not k.startswith('__')]
        if len(data_keys) != 1:
            raise ValueError(f"Expected one main variable in .mat file, found: {data_keys}")

        # Use np.asarray for compatibility with NumPy 2.x
        return np.asarray(mat[data_keys[0]], dtype=np.float32)

    def _load_mask(self):
        """
        Load a mask file. Supports .png images or MATLAB .mat files.

        Returns:
            np.ndarray: The loaded mask array.
        """
        if self.mask_path.endswith('.png'):
            return np.asarray(Image.open(self.mask_path))
        elif self.mask_path.endswith('.mat'):
            mat = scipy.io.loadmat(self.mask_path)
            data_keys = [k for k in mat.keys() if not k.startswith('__')]
            if len(data_keys) != 1:
                raise ValueError(f"Expected one variable in mask .mat file, found: {data_keys}")
            return np.asarray(mat[data_keys[0]])
        else:
            raise ValueError("Unsupported mask format. Use '.png' or '.mat'.")

    def flatten_data(self):
        """
        Reshape the hyperspectral data cube and mask into 2D arrays 
        for analysis or modeling.

        Returns:
            Tuple[np.ndarray, np.ndarray or None]: Flattened data and mask arrays.
        """
        data_np = np.asarray(self.data)
        H, W, B = data_np.shape
        data_flat = data_np.reshape(-1, B)
       
        if self.mask is not None:
            mask_flat = self.mask.reshape(-1)
        else:
            mask_flat = None

        return data_flat, mask_flat

    def normalize(self, method='zscore'):
        """
        Normalize the hyperspectral data in-place.

        Args:
            method (str): Type of normalization. Options:
                - 'zscore' : Zero-mean, unit-variance per band.
                - 'minmax' : Scales each band to [0, 1].
                - 'unit'   : Normalize each pixel (spectral vector) to unit norm.
        """
        data_np = np.asarray(self.data, dtype=np.float32)
        H, W, B = data_np.shape
        data_flat = data_np.reshape(-1, B)

        if method == 'zscore':
            means = np.mean(data_flat, axis=0)
            stds = np.std(data_flat, axis=0)
            stds[stds == 0] = 1.0  # <- avoid divide-by-zero
            out = (data_flat - means) / stds

        elif method == 'minmax':
            min_vals = np.min(data_flat, axis=0)
            max_vals = np.max(data_flat, axis=0)
            denom = (max_vals - min_vals)
            denom[denom == 0] = 1.0  # <- avoid divide-by-zero
            out = (data_flat - min_vals) / denom

        elif method == 'unit':
            norms = np.linalg.norm(data_flat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out = data_flat / norms

        else:
            raise ValueError(f"Unsupported normalization method: {method}")

        # harden against any remaining NaN/Inf
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        self.data = out.reshape(H, W, B).astype(np.float32, copy=False)
