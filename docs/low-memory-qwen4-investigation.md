# Qwen4-35B-A3B: investigação de execução com memória limitada

Status: investigação, sem alterações no código-fonte.
Branch: `investigation/low-memory-qwen4`
Objetivo: executar o UD-Q2_K_XL na Intel Arc B580 (12 GB), com orçamento aproximado de 11–11,5 GB de VRAM e 10 GB de RAM disponível para o processo/sistema, preservando desempenho útil.

## Objetivo prático

- Fazer o Qwen4-35B-A3B carregar e gerar de forma estável dentro dos limites de memória.
- Meta de desempenho desejada: aproximadamente 40 tok/s ou mais, com prefill aceitável.
- Referências de comparação do usuário: KoboldCpp em torno de 25 tok/s; Inkling2 Mini como alternativa funcional e mais rápida em algumas condições.
- Não sacrificar qualidade/quantização sem necessidade.
- Preservar o comportamento atual do ArcAngel. A solução experimental deve ser opt-in.
- Não alterar o código antes de concluir o mapeamento dos caminhos de acesso e apresentar uma estratégia.

## Modelo e arquivos

- O modelo Q2 tem um shard principal de aproximadamente 16,2 GB e um segundo shard de aproximadamente 11,5 GB que contém a tabela `per_layer_token_embd.weight` (PLE/ngram).
- Os especialistas Q2 somam aproximadamente 12,8 GB segundo as notas de desempenho do projeto.
- O modelo principal inclui também pesos densos, mixers, embeddings, LM head e outros tensores. A soma aproximada discutida para o modelo principal é ~17 GB, mas o shard PLE é separado.
- A PLE é mapeada por `mmap`; o tamanho do arquivo não significa que todo o arquivo esteja residente em RAM. O acesso é por páginas e pode provocar page faults/cache misses.
- O objetivo não é necessariamente reduzir o tamanho no disco. É evitar manter todos os especialistas residentes em RAM pinned simultaneamente.

## Descobertas confirmadas no código/documentação atual

### Loader e memória host

- `GgufFile` é um leitor GGUF v3 somente leitura e mapeia o arquivo com `mmap`.
- `GgufFile::release(data, bytes)` usa `madvise(MADV_DONTNEED)` e `posix_fadvise(POSIX_FADV_DONTNEED)` para aconselhar o kernel a descartar páginas; não remove o mapeamento inteiro.
- No loader Qwen4, os especialistas são atualmente copiados/alocados em memória host pinned via `sycl::malloc_host`. O loader também pode executar o repack durante o carregamento.
- Depois da cópia, as páginas do tensor original podem ser liberadas do page cache via `release()`.
- Assim, o caminho atual mantém todos os pesos dos especialistas em alocações host pinned. Para Q2, isso representa aproximadamente 12,8 GB, antes de considerar PLE, processo, staging e outros buffers.
- `Q4_NO_CPU` desativa o cálculo MoE na CPU, mas não elimina a alocação pinned integral dos especialistas.
- `Q4_ZC` altera caminhos de staging/zero-copy, mas não elimina a exigência atual de manter os especialistas alocados no host.
- `Q4_HOST_ROUTE` existe, mas não é por si só uma solução de memória limitada: o caminho ainda depende das estruturas de pesos host existentes e de staging.

### Cache e execução GPU

- O ArcAngel já possui cache de especialistas quentes na VRAM, com admissão/atualização por demanda.
- `Q4_CACHE_SLOTS` controla slots de especialistas por camada.
- `Q4_STAGE` controla o staging; padrão documentado: 24 slots (mínimo 8).
- `Q4_MARGIN_MB` reserva margem de VRAM; padrão documentado: 320 MB.
- Existem buffers auxiliares para prompt, scratch, KV, ativações, MTP/speculação, roteamento e cópias. Portanto, 11–11,5 GB não podem ser tratados como orçamento exclusivo do cache de especialistas.
- O cache GPU e o armazenamento host de origem são mecanismos distintos. Hoje, o cache GPU não elimina a alocação pinned de todos os especialistas.
- O caminho fused utiliza tabelas de ponteiros host e caminhos de kernel que podem ler diretamente de memória host pinned em cache miss. Não é seguro substituir esses ponteiros por endereços mmap sem verificar os requisitos SYCL/Level Zero e os caminhos de kernel.

### Formatos de repack

- O código contém formatos internos ArcAngel, incluindo `IQ3_XXSR`, `IQ3_SR`, `IQ4_XSR`, `Q4_KE`, `Q5_KE`, `Q6_KE` e `Q6_KP`.
- Esses IDs/layouts são específicos do ArcAngel e não são tipos GGUF/ggml padrão interoperáveis em leitores genéricos.
- O repack descrito em `PERF.md` reorganiza os bytes em layouts mais adequados aos kernels; a intenção é preservar os valores quantizados, não aumentar a precisão ou a quantidade de pesos.
- O leitor GGUF atual precisa reconhecer os tipos/layouts internos se eles forem gravados no arquivo customizado.
- Um GGUF customizado com tipos privados exige metadados explícitos de formato/versão e validação pelo loader ArcAngel. Leitores GGUF genéricos podem rejeitá-lo.
- Um conversor offline precisa transmitir tensor por tensor/blocos, sem carregar o modelo inteiro na RAM.
- A PLE deve permanecer separada e sem cópia/repack desnecessário, se a estrutura do loader permitir.

## Arquitetura candidata (ainda não implementada)

1. **Repack offline:** converter os tensores de especialistas para os layouts ArcAngel já usados pelos kernels e gravá-los em um arquivo customizado no disco.
2. **Backing store mmap:** manter os tensores de especialistas customizados mapeados no arquivo, sem copiar todos para grandes alocações pinned.
3. **Staging pinned limitado:** copiar apenas especialistas necessários para buffers host pinned de tamanho limitado, quando exigido pela transferência SYCL.
4. **Cache GPU existente:** manter especialistas quentes na VRAM; buscar os restantes no backing store por demanda.
5. **Orçamento global:** reservar explicitamente VRAM para pesos densos, KV, scratch, ativações, MTP, staging e runtime antes de definir slots de cache.
6. **Modo opt-in:** ativar o novo comportamento por configuração experimental, mantendo o loader atual como padrão e fallback.

Importante: RAM e VRAM formam uma hierarquia prática de armazenamento para o modelo, mas não são uma memória fisicamente unificada. Têm endereços, latências, bandwidth e requisitos de transferência diferentes.

## Riscos e questões ainda abertas

- **Ponteiros nos kernels fused:** mapear precisamente `hptr_dev_`, `DCache`, `f_csrc_`, `k_router_topk`, `k_fgu5` e `k_fdown5`; identificar todos os pontos que pressupõem host pinned.
- **Mmap e SYCL:** verificar se páginas mmap comuns podem ser registradas para DMA/zero-copy no backend Intel usado. Não presumir que podem. Caso contrário, usar staging pinned limitado.
- **Cache miss:** avaliar se o staging limitado preserva sobreposição CPU/GPU e o paralelismo atual sem serializar o decode.
- **CPU MoE:** a implementação CPU documentada suporta um conjunto restrito de formatos. A compatibilidade dos formatos Q2 `IQ3_XXS`, `IQ3_S` e `IQ4_XS` com o fallback CPU precisa ser confirmada; não assumir que o caminho CPU atual consegue executar todos os especialistas Q2.
- **PLE sob pressão de RAM:** o page cache da tabela PLE pode competir com o backing store e o staging. A documentação registra degradação importante quando as páginas PLE deixam de estar em cache.
- **Loader/shards:** verificar como `f0_` e `f1_` são selecionados e como os nomes/metadata dos dois shards são validados antes de definir o nome/estrutura do arquivo custom.
- **Validação:** exigir teste de equivalência/correção (`test-forward` e testes de decode/graph relevantes) e comparar saídas com o baseline.
- **Performance:** medir cold e warm, prefill, TTFT e decode separadamente; repetir testes. Os números atuais do `PERF.md` usam o modo pinned atual e não comprovam a viabilidade do novo modo de baixa RAM.

## Referências do repositório

- `src/qwen4.cpp`: loader, repack, cache e kernels Qwen4.
- `src/qwen4.h`: estruturas/modelo e ownership.
- `src/gguf_file.cpp` e `src/gguf_file.h`: parser/mmap GGUF.
- `src/qwen4_cpu.cpp` e `src/qwen4_cpu.h`: fallback MoE CPU.
- `docs/qwen4.md`: documentação do modelo e requisitos.
- `PERF.md`: resultados e experimentos de desempenho, inclusive os efeitos de page cache da PLE.

## Próximas etapas de investigação

1. Mapear o fluxo completo dos ponteiros dos especialistas no caminho fused e no caminho de referência.
2. Identificar o ponto mínimo para substituir a origem pinned integral por backing store mmap + staging pinned limitado.
3. Verificar formatos Q2 e o fallback CPU, sem pressupor suporte.
4. Inspecionar ownership/lifetime de `f0_`/`f1_` para manter mapeamentos vivos enquanto os kernels os utilizarem.
5. Definir o formato custom e o conversor offline somente depois de confirmar os requisitos do runtime.
6. Apresentar plano de alteração pequeno e isolado antes de tocar no código-fonte.

## Regra de segurança do trabalho

Nenhuma alteração de código-fonte, build ou comportamento padrão deve ser feita durante esta fase de investigação. Documentar descobertas e incertezas. Qualquer mudança futura deve ser pequena, opt-in, testável e reversível.
