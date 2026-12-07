from copy import deepcopy
import numpy as np
import pyvista as pv
import pyvistaqt as pvqt
import time
import sys
import random
import queue
from pathlib import Path
import ipywidgets as widgets
from IPython.display import display, clear_output
# import panel

"""
uv venv ./.venv_viz --python=3.9
.\.venv_viz\Scripts\activate

"""
# Create a queue for EEG data
# tasks = queue.Queue()

# Electrode names (adjust based on your headset)
electrode_names = ['AF3', 'AF4', 'AuxCMS', 'AuxDRL', 'CMS', 'DRL', 'F3', 'F4', 'F7', 'F8', 'FC5', 'FC6', 'O1', 'O2', 'P7', 'P8', 'T7', 'T8']

electrode_names_dict = {
    0:"AF3",
    1:"AF4",
    2:"Arm_R_Body",
    3:"ArmL_Body",
    4:"AuxCMS",
    5:"AuxDRL",
    6:"CMS",
    7:"DRL",
    8:"F3",
    9:"F4",
    10:"F7",
    11:"F8",
    12:"FC5",
    13:"FC6",
    14:"Headset_Back_Body",
    15:"O1",
    16:"O2",
    17:"P7",
    18:"P8",
    19:"T7",
    20:"T8",	
}

electrode_name_to_position_center = {
    'AF3': [-0.02849366665483203, -0.0731334302412427, -0.06309279727001485],
    'AF4': [0.02849366665483203, -0.07313343024976739, -0.06309279727001485],
    'Arm_R_Body': [0.05551410322883508, -0.027015664734477904, -0.03079282724493873],
    'ArmL_Body': [-0.05551410425847653, -0.027015660031019486, -0.030792982403052636],
    'AuxCMS': [-0.06634027689047482, -0.0030793339151980194, 0.012765326982607012],
    'AuxDRL': [0.06634027689047482, -0.0030793339151980194, 0.01276943341869375],
    'CMS': [-0.06563927965347782, -0.006030545767433053, -0.029458098261013078],
    'DRL': [0.06563927965347782, -0.006030545767433053, -0.029458098261013078],
    'F3': [-0.02363707810785255, -0.05494754518077494, -0.0826450100923021],
    'F4': [0.0236370781035902, -0.05494754518077494, -0.0826450100923021],
    'F7': [-0.04149985112566543, -0.0717646495774555, -0.019034005747378804],
    'F8': [0.04149985112566543, -0.0717646495774555, -0.019034005747378804],
    'FC5': [-0.05378159934215332, -0.04925838264772732, -0.050193148788608866],
    'FC6': [0.05378159934215332, -0.04925838264772732, -0.05019314879279459],
    'Headset_Back_Body': [0.0041755319549092755, 0.07179735000299484, -0.013438814943172376],
    'O1': [-0.023960385178350026, 0.08606975499185385, -0.014604999520661032],
    'O2': [0.023960385178350026, 0.08606975499185385, -0.014604999520661032],
    'P7': [-0.05509887202880335, 0.036132210952347504, -0.009576722499429188],
    'P8': [0.05509887202880335, 0.036132210952347504, -0.009576722499429188],
    'T7': [-0.06534174108801341, -0.02824034937506554, -0.013662302267152341],
    'T8': [0.06534174108801341, -0.02824034937506554, -0.013662302267152341],
 }


default_camera_pos = [(0.43777926837279874, 0.26995096452573575, -0.34661171636659727),
 (0.0, 0.02532198280096054, -0.03493778593838215),
 (-0.4055826038530254, -0.3500002111406305, -0.8443948150322302)]


class EEGVisualizer:
    """ 
    
    from src.phoemotivepocsensor3d.EEGVisualizer import EEGVisualizer

    
    """
    def __init__(self, model_path=None, update_interval=0.5, is_notebook=True):
        """
        Initialize the EEG visualizer
        
        Parameters:
        -----------
        model_path : str or Path, optional
            Path to the 3D model file (.glb or .obj)
        update_interval : float, optional
            Time interval between updates in seconds (default: 0.5)
        """
        self.update_interval = update_interval
        self.running = False
        self.is_notebook = is_notebook

        # Set up PyVista visualization for Jupyter
        if self.is_notebook:
            pv.set_jupyter_backend('trame')  # Use static backend for compatibility
            self.plotter = pv.Plotter(notebook=True)
        else:
            ## use pyqt to display in a separate window
            # pv.set_jupyter_backend('trame')  # Use static backend for compatibility
            # self.plotter = pv.Plotter()
            self.multi_plotter = pvqt.MultiPlotter(nrows=1, ncols=1, show=False, title='EEG Electrode Quality', toolbar=True, menu_bar=True, editor=True)
            self.plotter = self.multi_plotter[0, 0] #.add_mesh(pv.Sphere())

        # Load the 3D model
        if model_path is None:
            model_path = Path(__file__).resolve().parent / 'Resources' / 'meshes' / 'CompleteEmotivEpocEEG.glb'
        else:
            model_path = Path(model_path).resolve()
            
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        print(f"Loading 3D model from: {model_path}")
        self.headset = pv.read(model_path)

        # Create electrode spheres at predefined positions
        # These are approximate positions for the Emotiv EPOC headset
        # You'll need to adjust these based on your actual model
        self.electrode_names = deepcopy(electrode_names)
        self.electrode_names_dict = deepcopy(electrode_names_dict)
        self.electrode_name_to_position_center = deepcopy(electrode_name_to_position_center)
        self._electrode_name_to_index = {name: idx for idx, name in self.electrode_names_dict.items()}

        # GLB loads as nested MultiBlock (Node_21 -> Node_0..Node_20 -> Mesh_i).
        # PyVista 0.45 has get_index_by_name / keys, not get_block_by_name; names are Node_*, so map via electrode_names_dict indices.
        self.parts_root = self._get_parts_root(self.headset)
        self.body_meshes = []
        self.electrodes = {}
        for name in electrode_names:
            electrode = self._get_named_part_mesh(name)
            if electrode is not None:
                self.electrodes[name] = electrode
                print(f"Found electrode: {name}")
            elif name in self.electrode_name_to_position_center:
                position = self.electrode_name_to_position_center[name]
                sphere = pv.Sphere(radius=0.005, center=position)
                sphere.name = name
                self.electrodes[name] = sphere
                print(f"Created electrode sphere: {name} at position {position}")
            else:
                print(f"Warning: No mesh or position defined for electrode '{name}'")
        ## END for name in electrode_names...

        for idx, part_name in self.electrode_names_dict.items():
            if part_name in self.electrodes:
                continue
            part = self._get_part_mesh_by_index(idx)
            if part is not None:
                self.body_meshes.append(part)
        ## END for idx, part_name in self.electrode_names_dict.items()...

        self._add_scene_meshes(electrode_colors={name: 'yellow' for name in self.electrodes})
        
        # Add a title
        self.plotter.add_text("EEG Electrode Quality Visualization\nRed = Poor Quality, Green = Good Quality", position="upper_left", font_size=12, color='white')
        
        # Create interactive widgets
        if self.is_notebook:
            self.create_widgets()

        ## set default camera position
        self.plotter.camera_position = default_camera_pos


    @staticmethod
    def _unwrap_leaf(block):
        """Unwrap nested single-child MultiBlocks down to a leaf dataset."""
        while isinstance(block, pv.MultiBlock):
            if block.n_blocks == 0:
                return None
            block = block[0]
        return block


    def _get_parts_root(self, mesh):
        """Return the MultiBlock whose children are the per-part Node_* blocks."""
        root = mesh
        while isinstance(root, pv.MultiBlock) and root.n_blocks == 1 and isinstance(root[0], pv.MultiBlock):
            root = root[0]
        return root


    def _get_part_mesh_by_index(self, idx):
        if not isinstance(self.parts_root, pv.MultiBlock) or idx < 0 or idx >= self.parts_root.n_blocks:
            return None
        return self._unwrap_leaf(self.parts_root[idx])


    def _get_named_part_mesh(self, name):
        idx = self._electrode_name_to_index.get(name)
        if idx is None:
            return None
        return self._get_part_mesh_by_index(idx)


    def _add_scene_meshes(self, electrode_colors=None):
        """Add body (gray) + electrode meshes without double-drawing electrode parts."""
        electrode_colors = electrode_colors or {}
        for body in self.body_meshes:
            self.plotter.add_mesh(body, color='lightgray')
        ## END for body in self.body_meshes...
        for name, electrode in self.electrodes.items():
            self.plotter.add_mesh(electrode, color=electrode_colors.get(name, 'yellow'), name=name)
        ## END for name, electrode in self.electrodes.items()...


    def create_widgets(self):
        """Create interactive widgets for the visualization"""
        # Create sliders for each electrode
        self.sliders = {}
        self.slider_layout = widgets.Layout(width='300px')
        
        slider_widgets = []
        for name in electrode_names:
            slider = widgets.FloatSlider(
                value=0.5,
                min=0,
                max=1,
                step=0.01,
                description=f'{name}:',
                disabled=False,
                continuous_update=True,
                orientation='horizontal',
                readout=True,
                readout_format='.2f',
                layout=self.slider_layout
            )
            self.sliders[name] = slider
            slider_widgets.append(slider)
        
        # Create buttons for control
        self.random_button = widgets.Button(
            description='Randomize Values',
            button_style='info',
            tooltip='Generate random quality values'
        )
        self.random_button.on_click(self.on_random_button_click)
        
        self.start_stop_button = widgets.Button(
            description='Start Animation',
            button_style='success',
            tooltip='Start/Stop automatic updates'
        )
        self.start_stop_button.on_click(self.on_start_stop_button_click)
        
        self.reset_button = widgets.Button(
            description='Reset Values',
            button_style='warning',
            tooltip='Reset all values to 0.5'
        )
        self.reset_button.on_click(self.on_reset_button_click)
        
        # Create update interval slider
        self.interval_slider = widgets.FloatSlider(
            value=self.update_interval,
            min=0.1,
            max=2.0,
            step=0.1,
            description='Update Interval (s):',
            disabled=False,
            continuous_update=True,
            orientation='horizontal',
            readout=True,
            readout_format='.1f',
            layout=self.slider_layout
        )
        self.interval_slider.observe(self.on_interval_change, names='value')
        
        # Create output widget for status messages
        self.output = widgets.Output()
        
        # Arrange widgets
        self.button_box = widgets.HBox([self.random_button, self.start_stop_button, self.reset_button])
        self.slider_box = widgets.VBox(slider_widgets)
        self.control_box = widgets.VBox([
            widgets.HTML("<h3>Electrode Quality Controls</h3>"),
            self.button_box,
            self.interval_slider,
            widgets.HTML("<h4>Individual Electrode Quality</h4>"),
            self.slider_box,
            self.output
        ])
        
        # Connect sliders to update function
        for name, slider in self.sliders.items():
            slider.observe(self.on_slider_change, names='value')
        
    def on_slider_change(self, change):
        """Handle slider value changes"""
        # Get all current values
        quality_values = [self.sliders[name].value for name in electrode_names]
        # Update visualization
        self.update_visualization(quality_values)
        
    def on_random_button_click(self, b):
        """Handle random button click"""
        quality_values = self.generate_random_quality()
        # Update sliders
        for name, value in zip(electrode_names, quality_values):
            self.sliders[name].value = value
        
    def on_start_stop_button_click(self, b):
        """Handle start/stop button click"""
        if self.running:
            self.running = False
            self.start_stop_button.description = 'Start Animation'
            self.start_stop_button.button_style = 'success'
            with self.output:
                clear_output()
                print("Animation stopped")
        else:
            self.running = True
            self.start_stop_button.description = 'Stop Animation'
            self.start_stop_button.button_style = 'danger'
            with self.output:
                clear_output()
                print("Animation started")
            # Start animation in a separate thread
            import threading
            self.animation_thread = threading.Thread(target=self.animate)
            self.animation_thread.daemon = True
            self.animation_thread.start()
            
    def on_reset_button_click(self, b):
        """Handle reset button click"""
        # Reset all sliders to 0.5
        for name in electrode_names:
            self.sliders[name].value = 0.5
        with self.output:
            clear_output()
            print("Values reset to 0.5")
            
    def on_interval_change(self, change):
        """Handle interval slider change"""
        self.update_interval = change['new']
        
    def animate(self):
        """Run animation loop"""
        while self.running:
            quality_values = self.generate_random_quality()
            # Update sliders (which will trigger visualization update)
            for name, value in zip(electrode_names, quality_values):
                self.sliders[name].value = value
            time.sleep(self.update_interval)
    
    def update_visualization(self, quality_values):
        """
        Update the visualization with new quality values
        This creates a new plot each time instead of updating in-place
        """
        # Create a new plotter
        # plotter = pv.Plotter(notebook=True)
        self.plotter.clear()

        electrode_colors = {}
        for i, name in enumerate(electrode_names):
            if i < len(quality_values) and name in self.electrodes:
                quality = quality_values[i]
                electrode_colors[name] = [1 - quality, quality, 0]  # R,G,B
        ## END for i, name in enumerate(electrode_names)...
        self._add_scene_meshes(electrode_colors=electrode_colors)

        # Add title
        self.plotter.add_text("EEG Electrode Quality Visualization\nRed = Poor Quality, Green = Good Quality", position="upper_left", font_size=12, color='white')
        
        # Display the updated plot
        quality_str = ", ".join([f"{name}: {quality:.2f}" for name, quality in zip(electrode_names, quality_values)])

        if self.is_notebook:
            with self.output:
                clear_output(wait=True)
                display(self.plotter.show(jupyter_backend='static'))
                print(f"Quality values: {quality_str}")
        else:
            print(f"Quality values: {quality_str}")


    def generate_random_quality(self):
        """Generate random quality values for testing"""
        return [random.uniform(0, 1) for _ in range(len(electrode_names))]
    
    def show(self):
        """Display the visualization and widgets in the notebook"""
        # Initial visualization
        if self.is_notebook:
            # plot_widget = self.plotter.show(jupyter_backend='static')
            plot_widget = self.plotter.show(jupyter_backend='trame', return_viewer=True)

            # Create dashboard
            dashboard = widgets.VBox([
                plot_widget,
                self.control_box,
                self.output
            ])
            display(dashboard)
            
            # Show initial quality values
            with self.output:
                print("Ready. Adjust sliders or click buttons to update visualization.")
        else:
            ## non-notebook widget mode (pyqt)
            # MultiPlotter.show() only reveals the window; it does not run the Qt event loop.
            self.multi_plotter.show()
            app = self.multi_plotter.app
            exec_fn = getattr(app, 'exec', None) or getattr(app, 'exec_', None)
            if exec_fn is None:
                raise RuntimeError('Qt QApplication has no exec/exec_ method')
            exec_fn()


# Run the visualizer
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='EEG Electrode Quality Visualizer')
    parser.add_argument('--model', type=str, help='Path to the 3D model file (.glb or .obj)')
    parser.add_argument('--interval', type=float, default=0.5, help='Update interval in seconds (default: 0.5)')
    
    args = parser.parse_args()
    
    try:
        visualizer = EEGVisualizer(model_path=args.model, update_interval=args.interval, is_notebook=False)
        visualizer.show()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
        
