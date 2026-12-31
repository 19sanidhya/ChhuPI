# ChhuPI

ChhuPI masks sensitive information such as names, phone numbers, and bank account details in English, Hindi, and Hinglish messages.

## Try ChhuPI

[Open ChhuPI](https://chhupi-redaction.lemonpebble-87b96670.centralindia.azurecontainerapps.io)

To request login credentials, email [19sanidhya@gmail.com](mailto:19sanidhya@gmail.com?subject=ChhuPI%20access%20request) with the subject **ChhuPI access request**.

## Before and after fine-tuning

We evaluated ChhuPI on the same 750 synthetic messages before and after fine-tuning. Of the 639 messages containing sensitive information, **272 had a leak before fine-tuning and 9 had a leak afterward**.

| Measure | Before | After |
|---|---:|---:|
| Messages with a leak | 42.57% | 1.41% |
| Sensitive items fully masked | 63.31% | 99.29% |
| Messages without sensitive information incorrectly masked | 27.03% | 0.00% |
| Messages processed successfully | 67.87% | 99.87% |
| Exact-match F1 | 44.09% | 94.24% |

A leak means that any part of a sensitive item remained visible. Failed requests involving sensitive information also counted as leaks. Exact-match F1 balances precision and recall, counting a match only when both the text and its category are correct.

## Leakage by language

| Language | Before | After |
|---|---:|---:|
| English | 36.27% | 0.49% |
| Hindi | 48.15% | 1.85% |
| Hinglish | 42.92% | 1.83% |

The test labels were checked automatically without human review. Results on real conversations may differ.
