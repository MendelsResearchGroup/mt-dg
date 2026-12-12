"""Print palette and type sizes for the MT-dG figures."""
import matplotlib as mpl

INK = '#243746'
BLUE = '#24577A'
RUST = '#984A20'
TEAL = '#006B63'
PURPLE = '#704378'
GREY = '#475866'

def print_style():
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
        'axes.labelcolor': INK, 'text.color': INK, 'axes.edgecolor': GREY,
        'xtick.color': INK, 'ytick.color': INK, 'legend.fontsize': 11.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
