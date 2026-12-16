# Evidências do RAG

## Índice
```json
{
  "modelo_embedding": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "estrategia_chunk": "paragrafo com teto de caracteres e sobreposicao alinhada a palavra",
  "tamanho_chunk_caracteres": 450,
  "sobreposicao_caracteres": 80,
  "top_k": 5,
  "limiar_similaridade": 0.4,
  "limiar_similaridade_alta": 0.65,
  "min_termos_apoio": 2,
  "espaco": "cosseno",
  "documentos": 6,
  "trechos": 38,
  "similaridade_trecho_identico": 1.0,
  "arquivos": [
    "01_horarios_atendimento.txt",
    "02_convenios_aceitos.txt",
    "03_procedimentos_realizados.txt",
    "04_politica_cancelamento.txt",
    "05_preparo_procedimentos.txt",
    "06_valores_referencia.txt"
  ],
  "tamanho_medio_trecho": 201.3
}
```
## p1 — Qual o horário de atendimento aos sábados?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 01_horarios_atendimento.txt (trecho 3, similaridade 0.73): "Aos sábados o atendimento é das 8h às 12h e fica restrito a consultas já agendadas e a urgências de dor."

Trechos recuperados:
- 01_horarios_atendimento.txt trecho 3 similaridade 0.7257
  Aos sábados o atendimento é das 8h às 12h e fica restrito a consultas já agendadas e a urgências de dor. Não há expediente aos domingos nem em feriados nacionais. Na véspera de feriado a clínica encerra o atendimento às 16h.
- 01_horarios_atendimento.txt trecho 2 similaridade 0.6478
  A Clínica Odontológica Sorriso Norte funciona de segunda a sexta-feira, das 8h às 18h. A equipe administrativa faz intervalo de almoço entre 12h e 13h. Nesse intervalo a recepção continua atendendo ligações, mas a confirmação presencial de um horário novo só ocorre depois das 13h.
- 04_politica_cancelamento.txt trecho 2 similaridade 0.5475
  Desmarcar com pelo menos 24 horas de antecedência não gera custo e devolve a vaga para a agenda. Desmarcar no mesmo dia, no atendimento particular, gera taxa de reserva de R$ 40, cobrada no próximo agendamento particular. Avisar de manhã que não irá à consulta da tarde é cancelamento no mesmo dia e segue essa taxa.
- 01_horarios_atendimento.txt trecho 5 similaridade 0.5039
  A agenda trabalha com horário marcado. Atraso superior a 15 minutos obriga a remarcar a consulta. Chegar com 10 minutos de antecedência permite conferir documentos antes de entrar no consultório.
- 04_politica_cancelamento.txt trecho 5 similaridade 0.4679
  Atraso superior a 15 minutos cancela a consulta do dia e conta como falta. Atraso de até 15 minutos, por exemplo 10 minutos, ainda permite o atendimento, desde que o dentista não tenha chamado o próximo paciente.

## p2 — A clínica aceita Bradesco Dental para tratamento de canal?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 02_convenios_aceitos.txt (trecho 6, similaridade 0.77): "No Bradesco Dental a prevenção é atendida em rede livre."
- Segundo 02_convenios_aceitos.txt (trecho 6, similaridade 0.77): "Tratamento de canal exige autorização prévia do convênio, pedida com 3 dias úteis de antecedência."

Trechos recuperados:
- 02_convenios_aceitos.txt trecho 6 similaridade 0.7719
  No Bradesco Dental a prevenção é atendida em rede livre. Tratamento de canal exige autorização prévia do convênio, pedida com 3 dias úteis de antecedência. Sem a autorização, o canal não é iniciado pelo plano.
- 02_convenios_aceitos.txt trecho 2 similaridade 0.6307
  A unidade atende os convênios Odontoprev, Amil Dental, SulAmérica Odonto e Bradesco Dental. Quem não tem convênio é atendido como particular, pela tabela de referência da clínica.
- 03_procedimentos_realizados.txt trecho 2 similaridade 0.5735
  A unidade realiza avaliação clínica com plano de tratamento, profilaxia com aplicação de flúor, restauração em resina, tratamento de canal em dente anterior e em pré-molar, extração simples, raspagem periodontal por sessão, clareamento feito somente no consultório e orientação de higiene bucal.
- 03_procedimentos_realizados.txt trecho 6 similaridade 0.5086
  Antes de qualquer procedimento, o dentista confirma se o caso está na lista do que a unidade faz. Caso não esteja, a recepção informa o encaminhamento e não inicia o atendimento clínico.
- 02_convenios_aceitos.txt trecho 4 similaridade 0.4389
  No Amil Dental a avaliação e a limpeza podem ser realizadas na unidade. A avaliação tem coparticipação de R$ 30, paga no dia, direto na recepção.

## p3 — Preciso ficar em jejum para a avaliação inicial?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 06_valores_referencia.txt (trecho 3, similaridade 0.56): "Avaliação inicial: R$ 80."
- Segundo 05_preparo_procedimentos.txt (trecho 2, similaridade 0.46): "Não é preciso jejum."

Trechos recuperados:
- 06_valores_referencia.txt trecho 3 similaridade 0.5608
  Avaliação inicial: R$ 80. Esse valor é abatido se o paciente iniciar o tratamento em até 30 dias. O sinal para reservar a avaliação é de R$ 50, pago no agendamento e descontado no dia da consulta.
- 01_horarios_atendimento.txt trecho 4 similaridade 0.5016
  A primeira avaliação dura cerca de 40 minutos. O agendamento é feito com a recepção pelo telefone (11) 3456-7890 ou pelo WhatsApp (11) 98888-1200. O retorno de revisão pedido pelo dentista não ocupa a vaga da avaliação inicial e deve ser marcado à parte.
- 04_politica_cancelamento.txt trecho 4 similaridade 0.4646
  A mesma consulta pode ser remarcada no máximo duas vezes. A terceira mudança de horário exige uma nova avaliação, porque o plano de tratamento deixa de valer para aquela vaga.
- 05_preparo_procedimentos.txt trecho 2 similaridade 0.4629
  Na avaliação inicial o paciente come normalmente. Não é preciso jejum. É útil trazer exames odontológicos anteriores e a lista de remédios em uso.
- 04_politica_cancelamento.txt trecho 6 similaridade 0.4089
  Quem paga o sinal de R$ 50 da avaliação e cancela com 24 horas ou mais recebe o valor de volta como crédito na clínica, em até 10 dias úteis. O crédito não é devolvido em dinheiro. Cancelamento no mesmo dia não gera crédito do sinal.

## p4 — O que acontece se eu desmarcar a consulta no mesmo dia?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 04_politica_cancelamento.txt (trecho 2, similaridade 0.69): "Desmarcar no mesmo dia, no atendimento particular, gera taxa de reserva de R$ 40, cobrada no próximo agendamento particular."

Trechos recuperados:
- 04_politica_cancelamento.txt trecho 2 similaridade 0.6878
  Desmarcar com pelo menos 24 horas de antecedência não gera custo e devolve a vaga para a agenda. Desmarcar no mesmo dia, no atendimento particular, gera taxa de reserva de R$ 40, cobrada no próximo agendamento particular. Avisar de manhã que não irá à consulta da tarde é cancelamento no mesmo dia e segue essa taxa.
- 04_politica_cancelamento.txt trecho 5 similaridade 0.6682
  Atraso superior a 15 minutos cancela a consulta do dia e conta como falta. Atraso de até 15 minutos, por exemplo 10 minutos, ainda permite o atendimento, desde que o dentista não tenha chamado o próximo paciente.
- 04_politica_cancelamento.txt trecho 3 similaridade 0.5978
  No convênio, a falta é anotada na ficha. A terceira falta em um período de 90 dias suspende o agendamento online por 30 dias. Nesse período o paciente só marca pela recepção, por telefone. Não comparecer sem nenhum aviso também conta como falta.
- 04_politica_cancelamento.txt trecho 4 similaridade 0.5923
  A mesma consulta pode ser remarcada no máximo duas vezes. A terceira mudança de horário exige uma nova avaliação, porque o plano de tratamento deixa de valer para aquela vaga.
- 01_horarios_atendimento.txt trecho 5 similaridade 0.5895
  A agenda trabalha com horário marcado. Atraso superior a 15 minutos obriga a remarcar a consulta. Chegar com 10 minutos de antecedência permite conferir documentos antes de entrar no consultório.

## p5 — Quanto custa a profilaxia adulta no atendimento particular?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 06_valores_referencia.txt (trecho 4, similaridade 0.59): "Profilaxia adulta: R$ 180."

Trechos recuperados:
- 06_valores_referencia.txt trecho 3 similaridade 0.6286
  Avaliação inicial: R$ 80. Esse valor é abatido se o paciente iniciar o tratamento em até 30 dias. O sinal para reservar a avaliação é de R$ 50, pago no agendamento e descontado no dia da consulta.
- 06_valores_referencia.txt trecho 4 similaridade 0.5859
  Profilaxia adulta: R$ 180. Profilaxia infantil, até 12 anos: R$ 140. Restauração em resina de uma face: R$ 220. Canal de dente anterior: R$ 650. Canal de pré-molar: R$ 780. Extração simples: R$ 250. Raspagem periodontal: a boca é dividida em 2 sessões, a R$ 200 cada sessão. Clareamento de consultório, uma sessão: R$ 450. Radiografia periapical: R$ 40, cobrada à parte quando o dentista solicita.
- 02_convenios_aceitos.txt trecho 8 similaridade 0.5678
  No dia do atendimento o paciente leva carteirinha vigente, RG ou CNH e CPF. Paciente menor de idade comparece com o responsável legal. A clínica não consulta carência: essa informação é dada pelo próprio convênio. Se o convênio negar o procedimento, o paciente pode optar pelo pagamento particular daquele item.
- 02_convenios_aceitos.txt trecho 4 similaridade 0.5075
  No Amil Dental a avaliação e a limpeza podem ser realizadas na unidade. A avaliação tem coparticipação de R$ 30, paga no dia, direto na recepção.
- 02_convenios_aceitos.txt trecho 3 similaridade 0.4676
  No Odontoprev, nos planos básico e pleno, a cobertura combinada com a clínica inclui consulta, profilaxia e restauração simples. Implante e clareamento não entram nessa cobertura.

## p6 — A clínica realiza implante dentário?
Encontrou: True (esperado: True)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 03_procedimentos_realizados.txt (trecho 4, similaridade 0.53): "A Sorriso Norte não realiza implante dentário, prótese protocolo, cirurgia ortognática, aparelho ortodôntico fixo nem harmonização facial."

Trechos recuperados:
- 03_procedimentos_realizados.txt trecho 2 similaridade 0.5968
  A unidade realiza avaliação clínica com plano de tratamento, profilaxia com aplicação de flúor, restauração em resina, tratamento de canal em dente anterior e em pré-molar, extração simples, raspagem periodontal por sessão, clareamento feito somente no consultório e orientação de higiene bucal.
- 02_convenios_aceitos.txt trecho 2 similaridade 0.5866
  A unidade atende os convênios Odontoprev, Amil Dental, SulAmérica Odonto e Bradesco Dental. Quem não tem convênio é atendido como particular, pela tabela de referência da clínica.
- 03_procedimentos_realizados.txt trecho 4 similaridade 0.5258
  A Sorriso Norte não realiza implante dentário, prótese protocolo, cirurgia ortognática, aparelho ortodôntico fixo nem harmonização facial. Para aparelho fixo, a recepção entrega encaminhamento por escrito. Não há atendimento odontológico veterinário.
- 03_procedimentos_realizados.txt trecho 6 similaridade 0.5249
  Antes de qualquer procedimento, o dentista confirma se o caso está na lista do que a unidade faz. Caso não esteja, a recepção informa o encaminhamento e não inicia o atendimento clínico.
- 05_preparo_procedimentos.txt trecho 3 similaridade 0.5149
  Antes da profilaxia, a orientação é escovar os dentes ao sair de casa. Quem usa aparelho móvel traz a caixa para guardá-lo durante a limpeza.

## p7 — Qual é o cardápio de sobremesas do restaurante ao lado da clínica?
Encontrou: False (esperado: False)

Não encontrei essa informação na base interna da clínica. Os trechos recuperados não reuniram similaridade e termos em comum suficientes para sustentar uma resposta.

Trechos recuperados:
- 01_horarios_atendimento.txt trecho 6 similaridade 0.4893
  O endereço da unidade é Rua das Acácias, 120, Jardim das Flores, São Paulo — SP. A clínica não possui estacionamento próprio. Há vaga rotativa na rua em frente ao prédio, sem reserva de vaga para pacientes.
- 02_convenios_aceitos.txt trecho 5 similaridade 0.4768
  No SulAmérica Odonto o paciente apresenta a carteirinha vigente e um documento com foto. Procedimentos estéticos, entre eles o clareamento, não são cobertos por esse convênio na clínica.
- 01_horarios_atendimento.txt trecho 2 similaridade 0.4393
  A Clínica Odontológica Sorriso Norte funciona de segunda a sexta-feira, das 8h às 18h. A equipe administrativa faz intervalo de almoço entre 12h e 13h. Nesse intervalo a recepção continua atendendo ligações, mas a confirmação presencial de um horário novo só ocorre depois das 13h.
- 05_preparo_procedimentos.txt trecho 1 similaridade 0.4013
  Preparo e cuidados dos procedimentos da Clínica Odontológica Sorriso Norte
- 01_horarios_atendimento.txt trecho 1 similaridade 0.3846
  Horários de atendimento da Clínica Odontológica Sorriso Norte
