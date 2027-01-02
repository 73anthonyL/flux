[flux](../README.md)

# The public demo, and what a stranger could do to it

On [the demo's page](https://lu-anthony-73--flux.us-east.modal.run), visitors kill a server in the middle
of an answer and watch another one go on. Two things make it different from the rest of flux: anybody
can send it anything, and its GPU costs money for as long as somebody asks it something.

The first design had one hole that mattered. After its GPU time for the day was used up, the demo
refused questions, but it still said how its servers were. A program that asks for that all day would
have kept the GPU running, and the bill with it. It was found by reading the code as an attacker would,
before anything was online.

So now there are two machines ([`modal_app.py`](../deploy/modal_app.py)):

- **The door** ([`front.py`](../src/flux/front.py)) is public, small, and has no GPU. It serves the page, a
  recording from a T4 and the score.
- **The servers** answer only to a token that the door has.

| Somebody | What happens |
|---|---|
| follows the link, or is a search engine | The door answers alone. Only a press of a button wakes the GPU |
| asks how the servers are, all day | They are asked for 3 minutes after the last press of a button, then left alone |
| presses buttons all day | At most 20 per minute and address, and nothing gets through after 1.5 hours of GPU time per day |
| asks for 50 answers of a million tokens | The door writes every request again, from one question, its length, its temperature and whether to guess. Everything else is dropped, or refused if it makes no sense |
| puts buttons for the demo on another page | Refused, because a browser marks what comes from other pages |
| kills servers without a pause | One has to stay, and 5 seconds have to pass |
| leaves in the middle | The servers stop writing that answer |

If the door cannot read for a minute how long the GPU ran today, it shuts. All of this counts time with
flux's own code, so it is no replacement for a budget in the cloud's settings.

Questions are not stored. The score has counts and pauses, and visits are counted without writing
down addresses.

The tests ([`test_front.py`](../tests/test_front.py)) use a stand-in for the GPU that records whatever
reaches it. 44 bugs were planted in the door, and all are caught. At first one was not: asking the
servers once for every visitor, and not once for all, went unnoticed because the stand-in answered too
fast.

## What only the real cloud could show

Tried on Modal on January 1, 2027, before the link was given to anybody:

- Requests to the servers without the token, or with a wrong one, got a 401 and started no machine.
- The servers were ready 21 s and 32 s after the button was pressed, in two tries.
- One question was asked twice at temperature 0, and the second time the server that was writing was
  killed. Another one went on, and both answers had the same 1,356 characters.
- 24 requests in a row, each with another forged `X-Forwarded-For`, were counted as one visitor: the
  limit stopped the 23rd.
- The machines stopped by themselves after the visit.

It also showed a bug that the tests could not. Every answer failed, because the door passed on all headers
of the servers' answer, and Modal refuses an answer that has one of Modal's own. The stand-in had sent no
such header. Now it does, and the door passes on only the type and the text.
