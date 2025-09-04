"""A language sample analysis tool for CHILDES transcripts.

Usage
    scores.py {quit,help,log,models,analyze} ...

Files
    config.toml
    models.py
    parser.py
    scores.py
"""


from argparse import ArgumentError
from pathlib import Path
import re
from requests.exceptions import RequestException
from shlex import split
import sys

from openai import OpenAIError
import pandas as pd
import toml

from models import HFModel, OpenAIModel
from parser import Parser


with open('config.toml', 'r') as f:
    config = toml.load(f)


def _log_err(e):
    print(f'{type(e).__name__}:', e, file=sys.stderr)


class ScoreLog():
    """Log for language sample analysis results.

    Instance variables
        df -- pandas DataFrame containing scores

    Public methods
        reset -- remove all data from the log
        print -- write the log to a csv file
        write -- add a score to the log
        update -- add data from another log to the log
    """

    def __init__(self):
        """Log for language sample analysis results."""
        self.reset()

    def reset(self):
        """Remove all data from the log."""
        self.df = pd.DataFrame(columns=['File']).set_index('File')

    def print(self, out_file):
        """Write the log to a csv file.

        Parameters
            out_file -- path to the file to which to write the log"""
        try:
            self.df.to_csv(out_file)
        except PermissionError as e: _log_err(e)

    def write(self, file, method, score):
        """Add a score to the log.

        Parameters
            file -- name of the file analyzed
            method -- method by which the file was analyzed
            score -- result of language sample analysis
        """
        self.df.at[file, method] = score

    def update(self, other):
        """Add data from another log to the log.

        Parameters
            other -- ScoreLog from which to add data
        """
        self.df.update(other.df)


def _history(zsl):
    return [config['history'][0], config['history'][-1]] if zsl else config['history']

def _ipsyn(split):
    match split:
        case 'item':
            return [i for c in config['ipsyn'].values() for i in c.splitlines()]
        case 'category':
            return config['ipsyn'].values()
        case 'whole':
            return '\n'.join(config['ipsyn'].values())


def pfw(in_file):
    """Calculate the Proportion of Function Words for a transcript.

    Parameters
        in_file -- path to the file containing utterances to analyze
    """
    if in_file.suffixes != ['.ipcore-100', '.cex']: return -1
    with open(in_file, 'r') as f:
        data = [[t[:t.index('|')] for t in r.replace('~', ' ').split() if '|' in t]
                for r in list(f) if r.startswith('%mor:')]
    return sum(r.count(t) for t in config['func_pos'] for r in data) / sum(len(r) for r in data)


def mlu(in_file):
    """Extract the Mean Length of Utterance (MLU) for a transcript given by CLAN.

    Parameters
        in_file -- path to the file produced by CLAN containing the MLU score to extract
    """
    if in_file.suffixes != ['.mlu', '.cex']: return -1
    with open(in_file, 'r') as f:
        return float(re.search(r'\d+\.\d+', list(f)[-3]).group())


def clan(in_file):
    """Extract the Index of Productive Syntax (IPSyn) for a transcript given by CLAN.

    Parameters
        in_file -- path to the file produced by CLAN containing the IPSyn score to extract
    """
    if in_file.suffixes != ['.ipsyn-100', '.cex']: return -1
    with open(in_file, 'r') as f:
        return int(re.search(r'\d+', list(f)[-1]).group())


def llm(in_file, model, completions, utterance_split, ipsyn_split, zsl, **kwargs):
    """Analyze a transcript according to the Index of Productive Syntax using a large language
    model.

    Parameters
        in_file -- path to the file containing utterances to analyze
        model -- reference key for the model to use in analysis
        completions -- path to directory to which to which to write completions
        utterance_split -- number of utterances to include in a single request
        ipsyn_split -- division of IPSyn to include in a single request
        zsl -- whether to use zero-shot learning
    """
    if in_file.suffixes != ['.ipcore-100', '.cex']: return -1

    with open(in_file, 'r') as f:
        data = [r.removeprefix('*CHI:').strip() for r in list(f) if r.startswith('*CHI:')]

    prompts = (_history(zsl)[:-1] + [{
            'role': 'user',
            'content': _history(zsl)[-1]['content'].format(
                '\n'.join(data[r:r + utterance_split]), i)}]
        for r in range(0, 100, utterance_split) for i in _ipsyn(ipsyn_split))
    Path(completions).mkdir(parents=True, exist_ok=True)
    out_file = Path(completions, in_file.with_suffix('.llm').name)

    model.request(prompts, out_file, **kwargs)
    with open(out_file, 'r') as f:
        return sum(min(f.read().count(i[:i.index(':')]), 2) for i in _ipsyn('item'))


def _analyze(models, args):
    log = ScoreLog()

    if args.subcommand == 'llm':
        method = models[args.model].name
        kwargs = {
            'model': models[args.model],
            'completions': Path(args.completions) or Path(args.output).parent,
            'utterance_split': args.utterance_split,
            'ipsyn_split': args.ipsyn_split,
            'zsl': args.zsl}
        if type(args.model) == HFModel:
            kwargs['batch_size'] = config['batch_size']
    else:
        method = args.subcommand.upper()
        kwargs = {}

    for in_file in Path(args.input).iterdir():
        try:
            score = globals()[args.subcommand](in_file, **kwargs)
        except PermissionError as e: _log_err(e)
        except (OpenAIError, OSError, RequestException) as e:
            _log_err(e)
            return ScoreLog()
        if score > -1:
            log.write(in_file.stem, method, score)

    log.print(Path(args.output))
    return log


def _parser():
    parser = Parser(
        description='A language sample analysis tool for CHILDES transcripts.', add_help=False)
    subparsers = parser.add_subparsers(title='commands', dest='command', parser_class=Parser)

    quit_parser = subparsers.add_parser('quit', description='Exit the program.')
    help_parser = subparsers.add_parser('help', description='Print the program help message.')

    log_parser = subparsers.add_parser('log', description='Manage the data log.')
    log_subparsers = log_parser.add_subparsers(
        title='subcommands', dest='subcommand', parser_class=Parser)
    write_parser = log_subparsers.add_parser('write', description='Write the log to a file.')
    write_parser.add_argument('output', help='Path to the file to which to write the log')
    reset_parser = log_subparsers.add_parser('reset', description='Remove all data from the log.')

    models_parser = subparsers.add_parser(
        'models', description='Manage the large language models available for use in analysis')
    models_subparsers = models_parser.add_subparsers(
        title='subcommands', dest='subcommand', parser_class=Parser)
    print_parser = models_subparsers.add_parser(
        'print', description='Print a list of the available models.')
    add_parser = models_subparsers.add_parser('add', description='Add a new model.')
    add_parser.add_argument(
        'source', choices=['HF', 'OpenAI'], help='Source of the model to add')
    add_parser.add_argument('key', help='Reference key for the model to add')
    add_parser.add_argument('name', help='Name of the model to add')
    add_parser.add_argument('token', help='Token with which to access the model')
    remove_parser = models_subparsers.add_parser(
        'remove', description='Remove a model from the list of available models.')
    remove_parser.add_argument('key', help='Reference key of the model to remove')

    parent_parser = Parser(add_help=False)
    parent_parser.add_argument(
        'input', help='Path to the directory containing transcripts to analyze')
    parent_parser.add_argument('output', help='Path to the file to which to write scores')
    analyze_parser = subparsers.add_parser(
        'analyze', description='Analyze CHILDES transcripts through various methods.')
    analyze_subparsers = analyze_parser.add_subparsers(
        title='subcommands', dest='subcommand', parser_class=Parser)

    pfw_parser = analyze_subparsers.add_parser(
        'pfw',
        parents=[parent_parser],
        description='Analyze CHILDES transcripts according to the Proportion of Function Words.')
    mlu_parser = analyze_subparsers.add_parser(
        'mlu',
        parents=[parent_parser],
        description='Analyze CHILDES transcripts according to '
            'the CLAN implementation of the Mean Length of Utterance.')
    clan_parser = analyze_subparsers.add_parser(
        'clan',
        parents=[parent_parser],
        description='Analyze CHILDES transcripts according to '
            'the CLAN implementation of the Index of Productive Syntax.')

    llm_parser = analyze_subparsers.add_parser(
        'llm',
        parents=[parent_parser],
        description='Analyze CHILDES transcripts according to '
            'the Index of Productive Syntax using a large language model.')
    llm_parser.add_argument('model', help='Language model with which to analyze transcripts')
    llm_parser.add_argument(
        '-c', '--completions',
        help='Path to directory to which to which to write completions '
            '(defaults to parent of output file)')
    llm_parser.add_argument(
        '-u', '--utterance-split',
        default=config['utterance_split'],
        type=int,
        choices=[1,2,4,5,10,20,25,50,100],
        help='Number of utterances to include in a single request')
    llm_parser.add_argument(
        '-i', '--ipsyn-split',
        default=config['ipsyn_split'],
        choices=['item', 'category', 'whole'],
        help='Division of IPSyn items to include in a single request')
    llm_parser.add_argument(
        '-z', '--zsl',
        action='store_true',
        default=config['zsl'],
        help='Whether to use zero-shot learning rather than few-shot learning')

    return parser


def _execute(log, models, argv):
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except ArgumentError as e:
        _log_err(e)
        return 0

    if getattr(args, 'help', False) or args.command is None: return 0
    if args.command == 'quit': return 1
    if args.command == 'help':
        parser.print_help()
        return 0

    match (args.command, args.subcommand):
        case (_, None):
            _log_err(ArgumentError(None, f'The command {args.command} requires a subcommand.'))
        case ('log', 'write'):
            log.print(args.output)
        case ('log', 'reset'):
            log.reset()
        case ('models', 'print'):
            print(f'available models:', *(f'{k}:\t{models[k]}' for k in models.keys()), sep='\n')
        case ('models', 'add'):
            models[args.key] = globals()[f'{args.source}Model'](args.name, args.token)
        case ('models', 'remove'):
            models.pop(args.key, None)
        case ('analyze', _):
            log.update(_analyze(log, models, args))
    return 0


def main():
    log = ScoreLog()
    models = {}

    if len(sys.argv) == 1:
        while not _execute(log, models, split(input('>>> '))): continue
        return

    for arg in sys.argv[1:]:
        try:
            with open(arg, 'r') as f:
                while not _execute(log, models, split(next(f, 'quit'))): continue
        except FileNotFoundError as e: _log_err(e)
        log.reset()


if __name__ == '__main__':
    main()
