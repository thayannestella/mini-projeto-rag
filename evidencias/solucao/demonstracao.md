# Demonstração da mini solução

## Mensagem 1
Oi, queria marcar uma limpeza para sexta de manhã. Vocês atendem nesse horário?
Intenção: agendamento (confiança 0.98)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 01_horarios_atendimento.txt (trecho 2, similaridade 0.42): "A Clínica Odontológica Sorriso Norte funciona de segunda a sexta-feira, das 8h às 18h."
- Segundo 01_horarios_atendimento.txt (trecho 2, similaridade 0.42): "Nesse intervalo a recepção continua atendendo ligações, mas a confirmação presencial de um horário novo só ocorre depois das 13h."

Fontes:
- 01_horarios_atendimento.txt trecho 2 similaridade 0.42
- 01_horarios_atendimento.txt trecho 2 similaridade 0.42

## Mensagem 2
Meu convênio é Amil Dental. A avaliação tem coparticipação?
Intenção: convenio (confiança 0.99)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 02_convenios_aceitos.txt (trecho 4, similaridade 0.67): "No Amil Dental a avaliação e a limpeza podem ser realizadas na unidade."
- Segundo 02_convenios_aceitos.txt (trecho 4, similaridade 0.67): "A avaliação tem coparticipação de R$ 30, paga no dia, direto na recepção."
- Segundo 02_convenios_aceitos.txt (trecho 2, similaridade 0.64): "Quem não tem convênio é atendido como particular, pela tabela de referência da clínica."

Fontes:
- 02_convenios_aceitos.txt trecho 4 similaridade 0.67
- 02_convenios_aceitos.txt trecho 4 similaridade 0.67
- 02_convenios_aceitos.txt trecho 2 similaridade 0.64

## Mensagem 3
Quanto custa a extração simples no particular?
Intenção: valores (confiança 0.99)

Resposta fundamentada somente nos trechos recuperados da base interna da clínica:
- Segundo 06_valores_referencia.txt (trecho 4, similaridade 0.45): "Extração simples: R$ 250."

Fontes:
- 06_valores_referencia.txt trecho 4 similaridade 0.45

## Mensagem 4
Qual é o cardápio de sobremesas do restaurante ao lado?
Intenção: fora_de_escopo (confiança 0.98)

A mensagem foi classificada como fora de escopo do atendimento odontológico (horários, convênios, preparo, cancelamento, valores e procedimentos).
Não encontrei essa informação na base interna da clínica. Os trechos recuperados não reuniram similaridade e termos em comum suficientes para sustentar uma resposta.

Fontes: nenhuma.
