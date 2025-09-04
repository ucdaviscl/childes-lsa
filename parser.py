"""Argument parsing classes with variant behavior.

Exports
    Parser -- parser that does not exit on error or help
"""


from argparse import Action, ArgumentParser


class _HelpAction(Action):
    def __init__(self, help='Print this help message', *args, **kwargs):
        super().__init__(help=help, *args, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        parser.print_help()


class Parser(ArgumentParser):
    """Parser that doesn't exit on error or help."""

    def __init__(self, *args, **kwargs):
        """Parser that doesn't exit on error or help."""
        add_help = kwargs.get('add_help', True)
        kwargs.update({
            'add_help': False,
            'exit_on_error': False})
        super().__init__(*args, **kwargs)
        if add_help:
            self.add_argument('-h', '--help', nargs=0, action=_HelpAction)


__all__ = ['Parser']
