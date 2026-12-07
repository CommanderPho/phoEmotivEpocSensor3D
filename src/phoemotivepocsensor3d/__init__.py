from phoemotivepocsensor3d.Headset3DDebugWidget import Headset3DDebugWidget

__all__ = ['Headset3DDebugWidget']


def __getattr__(name: str):
    if name == 'EEGVisualizer':
        from phoemotivepocsensor3d.EEGVisualizer import EEGVisualizer
        return EEGVisualizer
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
