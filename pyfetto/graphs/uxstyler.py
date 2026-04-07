# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import re
import collections
from collections.abc import Callable, Iterable, Sequence
from itertools import groupby

from matplotlib.axis import Axis
from matplotlib.axes import Axes
from matplotlib import figure, font_manager
from matplotlib.legend import Legend
from matplotlib.text import Text
import matplotlib.pyplot as plt
import matplotlib.ticker as tkr
import seaborn as sns


FIG_HEIGHT_FULL = 4.47
FIG_HEIGHT_SHORT = 3.94
FIG_WIDTH_FULL = 12.23
FIG_WIDTH_2THIRD = 9.08
FIG_WIDTH_HALF = 5.98
FIG_WIDTH_HALFSHORT = 5.83
FIG_WIDTH_THIRD = 3.68
FIG_WIDTH_THIRDSHORT = 2.85
FIG_DEFAULT = (FIG_WIDTH_FULL, FIG_HEIGHT_FULL)
FIG_DPI_BIG = 150
FIG_DPI_SMALL = 72


ColRange = collections.namedtuple("ColRange", "primary dark light")
COL_ARM = ColRange("#0091bd", "#005771", "#00c2fd")
COL_BLUE = ColRange("#002b49", "#001c41", "#0052bc")
COL_YELLOW = ColRange("#ffc700", "#997700", "#ffd133")
COL_GREEN = ColRange("#95d600", "#487213", "#95de3a")
COL_ORANGE = ColRange("#ff6800", "#993f00", "#ff8733")
COL_GREY = ColRange("#7d868c", "#525555", "#a1a4a4")
COL_RED = ColRange("#e10600", "#a10500", "#ff7377")
COL_BROWN = ColRange("#90542f", "#5c3232", "#cca37a")
COL_BLACK = "#333e48"
COL_PALETTE_FULL = [
    COL_ARM,
    COL_BLUE,
    COL_YELLOW,
    COL_GREEN,
    COL_ORANGE,
    COL_GREY,
    COL_RED,
    COL_BROWN,
]
COL_PRIMARY = [col.primary for col in COL_PALETTE_FULL]
COL_DARK = [col.dark for col in COL_PALETTE_FULL]
COL_LIGHT = [col.light for col in COL_PALETTE_FULL]
COL_PALETTE = COL_PRIMARY + COL_DARK + COL_LIGHT
COL_TEXT = "0.35"
COL_LINES = "0.85"
COL_TEXT_DARKMODE = "0.95"
COL_LINES_DARKMODE = "0.35"

# Unknown-frequency styling (indeterminate CPU freq periods)
UNKNOWN_FREQ_COLOUR = "white"
UNKNOWN_FREQ_HATCH = "//////"
UNKNOWN_FREQ_EDGE = "black"


def palette_mod(
    ncolors: int, begincolor: str | None = None, endcolor: str | None = None
) -> list[str]:
    """
    Creates a new palette containing all colours from the default palette, but
    with begincolor and/or endcolor moved to the start and end respectively.
    Useful for charts where you want the first and/or last element to be
    specific colours, e.g. COL_GREY.primary to be moved to the start,
    or COL_BLACK to be added to the end, etc.

    Args:
        ncols (int): The number of colours this palette should contain
        begincolor (string): A colour to insert at the start of the palette
                              If it exists in the palette, it is moved instead.
                              If this is set to None, it is ignored.
        endcolor (string): A colour to append at the end of the palette
                            If it exists in the palette, it is moved instead.
                            If this is set to None, it is ignored.
    """
    newpalette = list(COL_PALETTE)
    if begincolor is not None:
        ncolors -= 1
    if endcolor is not None:
        ncolors -= 1
    if begincolor in newpalette:
        newpalette.remove(begincolor)
    if endcolor in newpalette:
        newpalette.remove(endcolor)
    newpalette = newpalette[:ncolors]
    if begincolor:
        newpalette.insert(0, begincolor)
    if endcolor:
        newpalette.append(endcolor)
    return newpalette


class UxStyler:  # pylint: disable=too-many-instance-attributes
    """
    Stylise matplotlib type charts to conform to the Arm Powerpoint Templates.

    Attributes:
        figdpi (int): DPI of the figure
        figsize (tuple(int, int)): Tuple of (width, height) of the figure
        figscale (float): A scaling factor to be applied to figsize
        edgecolor (str): Edge colour value - "1.0" is WHITE, "0.0" is BLACK
        gridcolor (str): Grid colour value - "1.0" is WHITE, "0.0" is BLACK
        labelcolor (str): Labels colour value - "1.0" is WHITE, "0.0" is BLACK
        textcolor (str): Text colour value - "1.0" is WHITE, "0.0" is BLACK
        xtickcolor (str): X tick colour value - "1.0" is WHITE, "0.0" is BLACK
        ytickcolor (str): Y tick colour value - "1.0" is WHITE, "0.0" is BLACK
        col_little (str): LITTLE cluster colour value - "1.0" is WHITE, "0.0" is BLACK
        col_mid (str): mid cluster colour value - "1.0" is WHITE, "0.0" is BLACK
        col_big (str): big cluster colour value - "1.0" is WHITE, "0.0" is BLACK
        col_elp (str): elp cluster colour value - "1.0" is WHITE, "0.0" is BLACK
        fontfig (int): The font size for the figure super title
        fonttitle (int): The font size for the chart title
        fontlabel (int): The font size for the labels
        fontaxes (int): The font size for the axes values
        fontvalues (int, optional): The font size of the data values
        font (str): The font name
        palette (list of str): List of hex RGB values denoting the palette
        xlabel (str): The X label string. Must be set
        ylabel (str): The Y label string. Must be set
        title (str, optional): The title string
        xgrid (bool): Whether to show the x grid
        ygrid (bool): Whether to show the y grid
        ticksmajor (int): Size of the major ticks
        ticksminor (int): Size of the minor ticks
        tickdir (str): Direction for ticks - ('in', 'out', 'inout')
        xlim (int or tuple(int, int), optional): The max (and optionally min) X
                                                 axis value. None for no limit
        ylim (int or tuple(int, int), optional): The max (and optionally min) Y
                                                 axis value. None for no limit
        xmajor (int, optional): Place a major tick every N values on the X axis
                                Automatic ticks are calculated if set to None
        ymajor (int, optional): Place a major tick every N values on the Y axis
                                Automatic ticks are calculated if set to None
        xminor (int, optional): Place a minor tick every N values on the X axis
                                Automatic ticks are calculated if set to None
        yminor (int, optional): Place a minor tick every N values on the Y axis
                                Automatic ticks are calculated if set to None
        xrot (str, optional): X label rotation value. None for auto calculation
        yrot (str, optional): Y label rotation value. None for auto calculation
        xtype (str, optional): One of 'auto', 'int', 'float', 'percent', 'str',
                               'multiindex':
                               'multiindex' will handle the special case where
                                            it is of type pandas MultiIndex
                               'auto' will auto detect based on the contents
                                      however does not handle the percent case
                               None will remove the ticks
        ytype (str, optional): One of 'auto', 'int', 'float', 'percent', 'str'
                               'auto' will auto detect based on the contents
                                      however does not handle the percent case
                               None will remove the ticks
        showdata (str): One of ('max', 'all', None)
                        'max' Only show values that >= the ylim max
                        'all' Show all values
                        None Show no values
                        If 'max' and no ylim is set, this is the same as None
        datarot (str): Data labels rotation value. Default is '30'
        gapfig (float, optional): The gap to add for the figure super title
        gaptitle (float, optional): The gap to add to the chart title
        gapxlabel (float, optional): The gap to add to the x axis label
        gapylabel (float, optional): The gap to add to the y axis label
        gapmultiindex (float, optional): The gap between multiindex levels
        gaplegend (float, optional): The gap to add to the legend
        gapvalues (float, optional): The gap to add to the data values
        legendtitle (str, optional): The legend title
        legendncols (int): Number of columns (items) to show on a single row
                           Default is the number of unique colours
        legendmap (dict, optional): A dictionary for relabelling legend labels
                                    Key is the existing label to rename,
                                    Value is the new label.
                                    If None, it removes that legend entry
    """

    def __init__(self) -> None:
        """
        Initialise default parameter values and set the global style.
        """
        # Figure dimensions
        self.figdpi = FIG_DPI_BIG
        self.figsize = FIG_DEFAULT
        self.figscale = 1.0

        # Figure colours
        self._darkmode = False
        self.edgecolor = COL_LINES
        self.gridcolor = COL_LINES
        self.labelcolor = COL_TEXT
        self.textcolor = COL_TEXT
        self.xtickcolor = COL_TEXT
        self.ytickcolor = COL_TEXT

        # ARM Colours
        self.col_little = COL_ARM.primary
        self.col_mid = COL_ORANGE.primary
        self.col_big = COL_GREEN.primary
        self.col_elp = self.col_big

        # Font sizes
        self.fontfig = 24
        self.fonttitle = 20
        self.fontlabel = 16
        self.fontaxes = 12
        self.fontvalues = None

        # Font
        avail_fonts = font_manager.get_font_names()
        if "Calibri" in avail_fonts:
            self.font = "Calibri"
        else:
            self.font = None

        # Colour palette
        self.palette = COL_PALETTE

        # Initialise above styles
        self.set_global_style()

        # Default labels
        self.xlabel = None
        self.ylabel = None
        self.title = ""

        # Grid
        self.xgrid = False
        self.ygrid = True

        # Axis parameters
        self.ticksmajor = 8
        self.ticksminor = 4
        self.tickdir = "in"
        self.xlim = None
        self.ylim = None
        self.xmajor = None
        self.ymajor = None
        self.xminor = None
        self.yminor = None
        self.xrot = None
        self.yrot = "horizontal"
        self.xtype = "auto"
        self.ytype = "auto"

        # Data values
        self.showdata = "max"
        self.datarot = "30"

        # Spacing
        self.gapfig = 0.05
        self.gaptitle = 0.05
        self.gapxlabel = 0.125
        self.gapylabel = None
        self.gapmultiindex = 0.1
        self.gaplegend = 0.4
        self.gapvalues = 0.05

        # Legend
        self.legendtitle = ""
        self.legendncols = len(COL_PALETTE_FULL)
        self.legendmap = {}

    def set_global_style(self) -> None:
        """
        Set the colours and font of all charts globally.

        This is called on initialisation of the class and affects matplotlib
        globally by utilising the seaborn module.
        """
        sns.set_context(
            "notebook",
            rc={
                "figure.figsize": tuple(x * self.figscale for x in self.figsize),
                "figure.dpi": self.figdpi,
            },
        )
        rc = {
            "axes.edgecolor": self.edgecolor,
            "grid.color": self.gridcolor,
            "axes.labelcolor": self.labelcolor,
            "text.color": self.textcolor,
            "xtick.color": self.xtickcolor,
            "ytick.color": self.ytickcolor,
        }
        if self.font is not None:
            rc["font.family"] = self.font
        sns.set_style("whitegrid", rc)
        sns.set_palette(self.palette, len(self.palette))
        # Legend colours are not propagated by seaborn's set_style, so
        # set them directly on matplotlib rcParams.
        bg = "black" if self._darkmode else "white"
        edge = "white" if self._darkmode else "black"
        plt.rcParams["legend.facecolor"] = bg
        plt.rcParams["legend.edgecolor"] = edge

    def set_darkmode(self, darkmode: bool = True) -> None:
        """
        Darkmode is useful if plot is transparent and it is inserted in a
        document with dark background.

        Args:
            darkmode (bool): If True, set darkmode colours
        """
        self._darkmode = darkmode
        if darkmode:
            self.edgecolor = COL_LINES_DARKMODE
            self.gridcolor = COL_LINES_DARKMODE
            self.labelcolor = COL_TEXT_DARKMODE
            self.textcolor = COL_TEXT_DARKMODE
            self.xtickcolor = COL_TEXT_DARKMODE
            self.ytickcolor = COL_TEXT_DARKMODE
        else:
            self.edgecolor = COL_LINES
            self.gridcolor = COL_LINES
            self.labelcolor = COL_TEXT
            self.textcolor = COL_TEXT
            self.xtickcolor = COL_TEXT
            self.ytickcolor = COL_TEXT
        self.set_global_style()

    def apply_darkmode_background(
        self,
        fig: figure.Figure,
        axes: Axes | Iterable[Axes] | None = None,
        legend: Legend | None = None,
    ) -> None:
        """
        Set figure, axes, and legend background colours based on darkmode state.

        Call this after creating the figure and all axes/legends. In darkmode,
        backgrounds are set to black and legend edges to white. In light mode,
        backgrounds are set to white.

        Args:
            fig (matplotlib.figure.Figure): The figure to style
            axes: A single Axes, an iterable of Axes, or None.
                  If None, all axes in the figure are styled.
            legend: A Legend object whose frame should be styled, or None.
        """
        bg = "black" if self._darkmode else "white"
        fig.set_facecolor(bg)

        if axes is None:
            axes = fig.get_axes()
        elif not hasattr(axes, "__iter__"):
            axes = [axes]
        for ax in axes:
            ax.set_facecolor(bg)

        if legend is not None and self._darkmode:
            frame = legend.get_frame()
            frame.set_facecolor("black")
            frame.set_edgecolor("white")

    def set_figure_size(self, fig: figure.Figure) -> None:
        """
        Set the size and dpi.

        Args:
            fig (matplotlib.figure.Figure): The figure to apply size and dpi to
        """
        fig.set_figwidth(self.figsize[0] * self.figscale)
        fig.set_figheight(self.figsize[1] * self.figscale)
        fig.set_dpi(self.figdpi)

    def set_grid(self, ax: Axes) -> None:
        """
        Set the grid.

        Args:
            ax (matplotlib.axes.Axes): The chart to apply the grid to
        """
        despine = {}
        if not self.xgrid:
            despine["left"] = True
            despine["right"] = True
        if not self.ygrid:
            despine["top"] = True
            despine["bottom"] = True
        if despine:
            sns.despine(ax=ax, **despine)
        ax.xaxis.grid(self.xgrid)
        ax.yaxis.grid(self.ygrid)
        # Set axis limits if provided
        # This can either be a single value (max)
        # or a list/tuple of two values (min, max)
        if self.xlim:
            if isinstance(self.xlim, (list, tuple)):
                ax.set_xlim(self.xlim)
            else:
                ax.set_xlim(right=self.xlim)
        if self.ylim:
            if isinstance(self.ylim, (list, tuple)):
                ax.set_ylim(self.ylim)
            else:
                ax.set_ylim(top=self.ylim)

    def set_ticks(self, ax: Axes) -> None:
        """
        Set the ticks.

        Args:
            ax (matplotlib.axes.Axes): The chart to apply the ticks to
        """
        # Enable/Disable ticks based on whether x or y type is None
        if self.xtype and self.ytype:
            axis = "both"
        elif self.xtype or self.ytype:
            axis = "x" if self.xtype else "y"
        else:
            return
        if self.xmajor:
            ax.xaxis.set_major_locator(tkr.MultipleLocator(self.xmajor))
        if self.ymajor:
            ax.yaxis.set_major_locator(tkr.MultipleLocator(self.ymajor))
        if self.xminor:
            ax.xaxis.set_minor_locator(tkr.AutoMinorLocator(self.xminor))
        if self.yminor:
            ax.yaxis.set_minor_locator(tkr.AutoMinorLocator(self.yminor))
        ax.tick_params(
            axis=axis, which="major", length=self.ticksmajor, direction=self.tickdir
        )
        ax.tick_params(
            axis=axis, which="minor", length=self.ticksminor, direction=self.tickdir
        )

    def set_data_labels(self, ax: Axes) -> None:
        """
        Set the actual numeric values to be rendered on the chart.

        This works only for vertical charts; barh will produce unknown results!

        Args:
            ax (matplotlib.axes.Axes): The chart to apply the data labels to
        """
        if self.showdata:
            limit = ax.get_ylim() if not self.ylim else self.ylim
            # Get the upper limit only
            if isinstance(limit, (tuple, list)):
                limit = limit[1]
            limit = int(limit)
            for patch in ax.patches:
                value = int(patch.get_height())
                if (self.showdata == "all") or (value >= limit):
                    # Middle of the point
                    x = patch.get_x()
                    x_offset = patch.get_width() / 2.0
                    # Top of the point, or top of the chart if point lies above
                    y = min(limit, value)
                    y_offset = limit * self.gapvalues
                    ax.text(
                        x + x_offset,
                        y + y_offset,
                        value,
                        rotation=self.datarot,
                        fontsize=self.fontvalues,
                        ha="center",
                        va="center",
                    )

    def set_title(self, ax: Axes) -> None:
        """
        Set the title.

        Args:
            ax (matplotlib.axes.Axes): The chart to apply the title to
        """
        if self.title is None:
            self.title = ""
        ax.set_title(self.title, fontsize=self.fonttitle)
        # Set padding for text
        if self.gaptitle:
            x, y = ax.title.get_position()
            ax.title.set_position([x, y + self.gaptitle])

    def set_labels(self, ax: Axes) -> None:
        """
        Set the x and y axis labels.

        Args:
            ax (matplotlib.axes.Axes): The chart to apply the labels to
        """
        # X AXIS
        if self.xtype == "multiindex":
            # Special case for if the labels are of type pandas MultiIndex
            self.format_multiindex_x(ax)
        else:
            # If xtype is not set, no labels will be drawn
            xlabels = []
            if self.xtype:
                # Change formatting of x tick labels based on xtype
                xlabels = UxStyler._label_formatter(
                    ax.xaxis, ax.get_xticks, ax.get_xticklabels, self.xtype
                )
                xlabels = UxStyler._multiindex_formatter(xlabels)
                if self.xrot is None:
                    self.xrot = UxStyler._label_rotation(xlabels)
            # Setup the ticks and labels
            if self.xrot in ("horizontal", "vertical", "0", "90", "180", "270", "360"):
                ha = "center"
            else:
                ha = "right"
            ax.set_xticklabels(
                xlabels, rotation=self.xrot, fontsize=self.fontaxes, ha=ha, va="top"
            )
        ax.set_xlabel(self.xlabel, fontsize=self.fontlabel)
        if self.gapxlabel:
            x, y = ax.xaxis.get_label().get_position()
            ax.xaxis.set_label_coords(x, y - self.gapxlabel)

        # Y AXIS
        # If xtype is not set, no labels will be drawn
        ylabels = []
        if self.ytype:
            # Change formatting of y tick labels based on ytype
            ylabels = UxStyler._label_formatter(
                ax.yaxis, ax.get_yticks, ax.get_yticklabels, self.ytype
            )
            ylabels = UxStyler._multiindex_formatter(ylabels)
            if self.yrot is None:
                self.yrot = UxStyler._label_rotation(ylabels)
        # Setup the ticks and labels
        if self.yrot in ("horizontal", "vertical", "0", "90", "180", "270", "360"):
            va = "center"
        else:
            va = "top"
        ax.set_yticks(ax.get_yticks().tolist())
        ax.set_yticklabels(
            ylabels, rotation=self.yrot, fontsize=self.fontaxes, ha="right", va=va
        )
        ax.set_ylabel(self.ylabel, fontsize=self.fontlabel)
        if self.gapylabel:
            x, y = ax.yaxis.get_label().get_position()
            ax.yaxis.set_label_coords(x - self.gapylabel, y)

    def set_legend(self, axfig: Axes | figure.Figure, show: bool) -> None:
        """
        Set the legend.

        Args:
            axfig (matplotlib.axes.Axes or figure.Figure): Axes or Figure
            show (bool): Display the legend
        """
        if show:
            if isinstance(axfig, figure.Figure):
                # When rendering a legend for the entire figure,
                # use the first axes in the figure for the handles and labels
                # and set up a different scale for gaplegend
                ax = axfig.axes[0]
                gap = self.gaplegend / 10.0
            else:
                ax = axfig
                gap = self.gaplegend
            handles, labels = ax.get_legend_handles_labels()
            # Remap legend labels:
            # legendmap is of type dictionary: {'oldname': 'newname'}
            # A value of None means remove this from the legend
            if self.legendmap:
                for i, label in enumerate(labels):
                    if label in list(self.legendmap):
                        if self.legendmap[label] is None:
                            del labels[i]
                            del handles[i]
                        else:
                            labels[i] = self.legendmap[label]
            # Format the labels to look nice if using multiindex labels
            labels = UxStyler._multiindex_formatter(labels)
            # Draw the legend
            axfig.legend(
                handles,
                labels,
                title=self.legendtitle,
                ncol=self.legendncols,
                fontsize=self.fontaxes,
                loc="lower center",
                bbox_to_anchor=(0.5, -gap),
            )
        elif not isinstance(axfig, figure.Figure):
            axfig.legend().remove()

    def format_multiindex_x(self, ax: Axes) -> None:
        """
        Format the X axis for multiindex support.

        Args:
            ax (matplotlib.axes.Axes): Axes to format
        """

        def _add_line(ax: Axes, x: float, y: float, length: float) -> None:
            """
            Draws a vertical line on the given axes

            Args:
                ax (matplotlib.axes.Axes): Axes to plot lines onto
                x (float): The x position of the line, as a float value between
                           0 and 1 relative to the axes, where 0 is left
                y (float): The y position of the line, as a float value between
                           0 and 1 relative to the axes, where 0 is bottom
                length (float): The length of the line to plot, as a float
                                value between 0 and 1 relative to the axes
            """
            line = plt.Line2D(
                [x, x], [y, y + length], transform=ax.transAxes, c=self.edgecolor
            )
            line.set_clip_on(False)
            ax.add_line(line)

        def _process_labels(ax: Axes) -> list[list[tuple[str, int]]]:
            """
            Parses the x axis labels and formats them for multiindex plotting.

            Args:
                ax (matplotlib.axes.Axes): Axes to obtain labels from

            Returns:
                (list): A list, where each entry denotes a level in the
                        multiindex. Each element is a list, where each entry
                        denotes a tuple containing a string and an integer.
                        The string is the label to draw. The integer is the
                        number of chart elements it spans across.
                        Special case for the last level, as it should always
                        depict a single span per element.
            """

            def squash_data(d: Sequence[str]) -> list[tuple[str, int]]:
                return [(k, len(list(g))) for k, g in groupby(d)]

            labels = [str(x.get_text()) for x in ax.get_xticklabels()]
            labels = [[x.strip("( )") for x in line.split(",")] for line in labels]
            labels = zip(*labels)
            results = []
            for i, label in enumerate(labels[:-1]):
                if i == 0:
                    parent = squash_data(label)
                    results.append(parent)
                else:
                    tmp = []
                    s = 0
                    for _, n in parent:
                        tmp.extend(squash_data(label[s : s + n]))
                        s += n
                    parent = tmp
                    results.append(tmp)
            results.append([(x, 1) for x in labels[-1]])
            return results[::-1]

        # Plot the labels and lines
        labels = _process_labels(ax)
        ax.set_xticklabels("")
        self.gapxlabel *= len(labels)
        self.gaplegend += self.gapxlabel
        # Using transform so need to know the size of the axis to scale
        scale = 1.0 / max(len(x) for x in labels)
        y = 0.0
        # Loop the processed multiindex list levels
        for label in labels:
            x = 0.0
            y -= self.gapmultiindex
            # Loop the processed multiindex levels for labels and spans
            for label_text, n in label:
                gap = scale * n
                # Add left line
                _add_line(ax, x, y, self.gapmultiindex)
                # Move to middle of gap
                x += gap / 2.0
                # Draw label
                ax.text(x, y, label_text, ha="center", transform=ax.transAxes)
                # Move to end of gap
                x += gap / 2.0
            # Add final right line
            _add_line(ax, x, y, self.gapmultiindex)

    def format_axes(
        self,
        ax: Axes,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: bool = True,
    ) -> None:  # pylint: disable=r0913
        """
        Format the given axes.

        Both xlabel and ylabel must be set, either with the class parameters
        or with this function.

        Args:
            ax (matplotlib.axes.Axes): The chart to apply formatting to
            xlabel (str, optional): The x axis label string
            ylabel (str, optional): The y axis label string
            title (str, optional): The title string
            legend (bool): Display the legend
        """
        # Text labels
        if xlabel is not None:
            self.xlabel = xlabel
        if ylabel is not None:
            self.ylabel = ylabel
        if title is not None:
            self.title = title
        # Both x and y labels must be set
        if self.xlabel is None or self.ylabel is None:
            logging.warning("Missing x and/or y labels")
            return
        # Format Functions
        # Hide the lines E.g. around the bars with barcharts
        plt.setp(ax.patches, linewidth=0)
        self.set_grid(ax)
        self.set_ticks(ax)
        self.set_data_labels(ax)
        self.set_title(ax)
        self.set_labels(ax)
        self.set_legend(ax, legend)

    def format_figure(
        self,
        fig: figure.Figure,
        title: str = "",
        legend: bool = False,
        tight: bool = True,
    ) -> None:
        """
        Format the given figure.

        Args:
            fig (matplotlib.figure.Figure): The figure to apply formatting to
            title (str, optional): A 'super title' for the overall figure
            legend (bool): Only display one legend
            tight (bool): Use tight layout for the figure
        """
        self.set_figure_size(fig)
        if title:
            fig.suptitle(title, y=1 + self.gapfig, fontsize=self.fontfig)
        self.set_legend(fig, legend)
        if tight:
            fig.tight_layout()

    @staticmethod
    def _multiindex_formatter(labels: list[str]) -> list[str]:
        """
        Format multiindex labels to look better.

        Args:
            labels (list of str): The list of labels to format
                                  For any multiindex formatted labels,
                                  reformat to look better
                                  E.g. '(first, second)' => 'first\nsecond'
        Returns:
            (list of str): The list of modified labels
        """
        return [
            "\n".join(x.strip("()").split(", ")) if re.search(r"\(.*,.*\)", x) else x
            for x in labels
        ]

    @staticmethod
    def _label_formatter(
        axis: Axis,
        tickfunc: Callable[[], Sequence[float]],
        labelfunc: Callable[[], Sequence[Text]],
        axistype: str,
    ) -> list[str]:
        """
        Format the given axis labels based on its type.

        Args:
            axis (matplotlib.axis.Axis): [x|y]axis to apply formatting to
            tickfunc (function): get_[x|y]ticks function for the axes
            labelfunc (function): get_[x|y]ticklabels function for the axes
            axistype (str): One of ('int', 'float', 'percent', 'str', 'auto')
                            'int' Rounded whole integer values
                            'float' Floating point values
                            'percent' Float to percentage where 1.0 is '100%'
                            'str' Uses 'labelfunc' instead of 'tickfunc'
                            'auto' (default) Determine the type automatically
        Returns:
            (list of str): A list of formatted strings for the axis labels
        """

        # Cast string to a type and see if it passes
        def _is_type(string: str, typecast: Callable[[str], object]) -> bool:
            try:
                typecast(string)
                return True
            except ValueError:
                return False

        # Auto detect the type. !!!Does not autodetect 'percentage' types!!!
        if axistype == "auto":
            # If a label has been provided, get the first instance for checking
            sample = labelfunc()[0].get_text()
            # If label is blank, revert to tick instead
            sample = sample if sample else tickfunc()[0]
            # Check if it is type 'int' (covers floats too)
            if _is_type(sample, int):
                # If there is no fractional part, then set to int
                if int(sample) % 1 == 0:
                    axistype = "int"
                else:
                    axistype = "float"
            elif _is_type(sample, float):
                axistype = "float"
            else:
                # Default to string
                axistype = "str"
        # Create the resulting labels based on axistype
        if axistype == "int":
            labels = [int(x) for x in tickfunc()]
            # In the event that the max is smaller than the number of ticks,
            # Recalculate majors and set labels accordingly
            if len(labels) > max(labels):
                axis.set_major_locator(tkr.MaxNLocator(nbins=max(labels), integer=True))
                labels = [int(x) for x in tickfunc()]
        elif axistype == "float":
            labels = [float(x) for x in tickfunc()]
        elif axistype == "percent":
            labels = ["{:.0f}%".format(x * 100) for x in tickfunc()]
        else:  # 'str'
            labels = [x.get_text() for x in labelfunc()]
        # Return labels as strings in case of rotation formatting
        return [str(x) for x in labels]

    @staticmethod
    def _label_rotation(labels: list[str]) -> str:
        """
        Calculate the rotation value for labels so they do not overlap.
        Default is to rotate 30 degrees if the longest line is > 24 characters.

        Args:
            labels (list of str): The list of labels to process lengths for
            threshold (int): If the length exceeds this value, set rotation
        Returns:
            (str): 'horizontal' or `rotation` if threshold is met
        """
        longestlength = len(
            max([max(label.split("\n"), key=len) for label in labels], key=len)
        )
        return "30" if (longestlength > 24) else "horizontal"
