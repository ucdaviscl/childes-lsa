# CHILDES LSA

A language sample analysis tool for CHILDES transcripts.

## Usage

```scores.py {quit,help,log,models,analyze} ...```

## Files

`config.toml`
`models.py`
`parser.py`
`scores.py`

## Details

Transcripts may be analyzed using any of the following methods:

- local implementation of the Proportion of Function Words (with parts of speech given by CLAN; PFW)
- CLAN implementation of the Mean Length of Utterance (MLU)
- CLAN implementation of the Index of Productive Syntax (CLAN)
- analysis by an LLM according to the Index of Productive Syntax (LLM)

Models from OpenAI and HuggingFace may be used for analysis using an LLM. LLM prompts may be varied according to the number of utterances per prompt, the division of IPSyn items provided per prompt, and whether few-shot or zero-shot learning is used.

To produce files that can be used by this program from CHILDES transcripts, run the following command in the CLAN program:

```ipsyn +t*chi +o +leng filename.cha```

To produce files from which MLU scores can be extracted, the following command must additionally be run:

```mlu +t*chi +f filename.ipcore-100.cex```
