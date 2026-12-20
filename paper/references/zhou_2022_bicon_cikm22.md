End-to-end Modularity-based Community Co-partition in
Bipartite Networks
CangqiZhou YuxiangWang JingZhang∗
NanjingUniversityofScienceand NanjingUniversityofScienceand NanjingUniversityofScienceand
Technology Technology Technology
Nanjing,China Nanjing,China Nanjing,China
cqzhou@njust.edu.cn 120106022610@njust.edu.cn jzhang@njust.edu.cn
JiqiongJiang DianmingHu
ZhejiangLab Sensedeal.ai
Hangzhou,China Beijing,China
jiangjiqiong@zhejianglab.com dmh@sensedeal.ai
ABSTRACT KEYWORDS
Resolvingcommunitystructureinnetworksisofsignificantbenefit Community co-partition, Bipartite networks, Graph neural net-
forbothscientificinquiriesandpracticalapplications.Recently, works,End-to-endlearning,Modularity
deepneuralnetworkshavedemonstratedexcellentperformance
ACMReferenceFormat:
onvariousgraphminingtasks,includingcommunitydetection.
CangqiZhou,YuxiangWang,JingZhang,JiqiongJiang,andDianming
However,therearestillsomechallengesthatareurgenttobead- Hu.2022.End-to-endModularity-basedCommunityCo-partitioninBi-
dressed.First,beingfrequentlyformulatedinanunsupervisedset- partite Networks. In Proceedings of the 31st ACM International Confer-
ting,communitydetectionhasbeenprovedtobemoreresistantto enceonInformationandKnowledgeManagement(CIKM’22),October17–
theadvantagesofend-to-endlearning.Manydeepmethodscarry 21,2022,Atlanta,GA,USA.ACM,NewYork,NY,USA,10pages.https:
outclusteringalgorithmsaftertheacquisitionofnoderepresen- //doi.org/10.1145/3511808.3557309
tations.Second,veryfewstudiesconsidertheheterogeneityofa
1 INTRODUCTION
largenumberofreal-worldnetworksinend-to-endcommunityde-
tection.Forinstance,thebuildingblocksofgeneralheterogeneous Networkshavebecomeanextremelyfunctionalandpracticalmod-
networksarethebipartitemodel,whichisaubiquitousstructure eling tool for complex systems that involve interacting objects,
wheretwotypesofnodesco-exist.Inviewofthesechallenges,we especiallyintheeraofboomingmobileInternettechnologiesand
studytheend-to-endcommunityco-partitionoftwotypesofnodes socialmediaapplications.Animportantandubiquitousfeatureof
in bipartite networks. Specifically, we extend both spectral and real-worldnetworksisthatthedistributionofedgesoftenshows
spatialgraphconvolutionoperatorstobipartitestructuresfornode inhomogeneitywithinlocalgroups,withhighintra-groupdensities
featureencoding.Thenweformulateanovellossfunctionwitha andlowinter-groupdensities.Thistopologicalfeatureiscalled
modularity-basedobjective,aswellastwocollapsedregularizations communitystructure[16].Communitydetectionisofsignificant
forproducingmoreinformativecommunityassignmentmatrices. valueformanyscientificandapplicationtasks.Inprotein-protein
Co-partitionsofnodescanbedirectlyachievedbyoptimization interactionnetworks,acommunityoftenshowsrelativelyinde-
withstochasticgradientdescentundertheproposedframework. pendent function within a cell [26]. In social networks such as
Comprehensiveempiricalanalysis,comparedwithvarioustypes Twitter,theimpactofcommunitystructureoncascadingdiffusion
of classic and deep methods, demonstrates the efficacy and the ofretweetshasbeenconfirmed[39].
scalabilityoftheproposedmethod. Realnetworksfrequentlyexhibitheterogeneity,whichmeans
therearemultipletypesofnodesandedgesco-existinginanetwork.
CCSCONCEPTS Amongvarioustypesofheterogeneousnetworks,animportant
•Informationsystems→Clustering. buildingblockisthebipartite structure,inwhichtherearetwo
typesofnodes,andedgesareonlyallowedtoconnectdifferent
types.Alargenumberofscientificstudiesandapplicationsrelyon
∗Correspondingauthor.
suchbipartitemodel,forinstance,drug-proteininteractions[32],
authorswritingarticlesorblogs[29],etc.Communitystructure
Permissiontomakedigitalorhardcopiesofallorpartofthisworkforpersonalor
inbipartitenetworksdoesnotfitthecommonly-usedassortative
classroomuseisgrantedwithoutfeeprovidedthatcopiesarenotmadeordistributed
forprofitorcommercialadvantageandthatcopiesbearthisnoticeandthefullcitation definition[25],whichrequiresdetectionmethodstoco-partition
onthefirstpage.CopyrightsforcomponentsofthisworkownedbyothersthanACM differenttypesofnodesintoconsistentcommunities.
mustbehonored.Abstractingwithcreditispermitted.Tocopyotherwise,orrepublish,
Developingpowerfulalgorithmictoolsforcommunitydetection
topostonserversortoredistributetolists,requirespriorspecificpermissionand/ora
fee.Requestpermissionsfrompermissions@acm.org. haslongbeenamajortopicinnetwork-relatedstudies[10].Classic
CIKM’22,October17–21,2022,Atlanta,GA,USA methodsincludespectraloptimizationofthemodularitymeasure
©2022AssociationforComputingMachinery.
[31],probabilityflowofrandomwalks[34],statisticalinference
ACMISBN978-1-4503-9236-5/22/10...$15.00
https://doi.org/10.1145/3511808.3557309 ofblockmodel[1],etc.However,asincreasinglylargerdatasets
2711

CIKM’22,October17–21,2022,Atlanta,GA,USA CangqiZhouetal.
withmorecomplexsettings(suchasattributefeaturesandhetero- • AnovelframeworkcalledBiCoNisproposedforBipartite
geneousnodetypes)emergeinrealapplications,classicmethods CommunitydetectionusingdeepgraphneuralNetworks.
seemtobelessapplicableduetotheirhighcomputationalcost • EvaluatedunderBarber’sbipartitemodularity,BiCoNachieves
[37].Fortunately,withtherapidadvancementofdeeplearning, state-of-the-artperformanceoncommunityco-partitiontasks.
especiallygraphneuralnetwork(GNN)modelssuchasgraphcon- Andthisframeworkcanbeeasilyscaledtolargenetworks.
volutionalnetworks(GCN)[23],morescalableandflexiblesolutions
areproposedforcommunitydetection[22].
2 RELATEDWORK
Challenge1.However,therearestilltwonewlyemergingchal-
lengesthatmotivatethisstudy.Thefirstisaboutend-to-endlearn- 2.1 BipartiteCommunityDetection
ing.Mostofexistingstudiesthatleveragedeeplearningforcom- Dhillon[7]isarguablyamongtheveryfirstresearcherswhostud-
munitydetectioncanbecategorizedinto3paradigms:(1)learn ied partition problems in bipartite networks. The proposed Co-
integratednetworkrepresentationsatfirst,andthenperformsome Clustering algorithm can be adopted to achieve reasonable bi-
off-the-shelf clustering algorithms such ask-means or spectral partitionsbysolvingaspectralproblemusingSVD,andthenper-
clustering[20,27,45,47];(2)re-formulatetheproblemasasemi- formingk-meansalgorithm.Klugeretal.[24]extendedDhillon’s
supervisedorsupervisedtask[6,21];(3)directlyoutputclustering ideaandappliedtheBi-Clusteringalgorithmingenedatasets.This
resultsinanend-to-endmanner.Frommanysurveys,weobserve Bi-Clusteringalgorithmallowsthenumberofcommunitiesinone
thatthefirstandthesecondparadigmspredominateinexisting parttobedifferentfromthenumberofcommunitiesinanother
studies[22,37].Theprobablereasonisthatmuchofthepowerof part.Barber[2]re-definedthewidely-usedmodularitycriterionfor
deeplearningcomesfromin-depthrepresentationoftheinput,and bipartitenetworks,andproposedaheuristicoptimizationmethod
efficientlearningwithmassivelabeleddata,whichmakesunsu- forthismeasure.AnotherimportantresearchbranchistouseLabel
pervisedlearningongraphsmoreresistanttotheadvantagesof Propagation(LP)forcommunitydetection[33].LPrevealscom-
deeplearningtechniques[38].However,thesetwoparadigmsei- munitiesbyiterativelypropagatingnodelabelsuntilconvergence,
therexcludetheend-goal,i.e.clustering,duringlearning,orrequire whichisverysimilartoepidemicspreadingonnetworks.
dataannotationworkloads.Weaimtobridgethegapandresolve Theseclassicalmethodsdetectcommunitieseitherbysolving
communitiesbyanend-to-enddeepunsupervisedapproach. anoptimizationproblem,whichissometimescomputationallyex-
Challenge2.Thesecondchallengeisthat,althoughsomestud- pensive,orbyusingsomeheuristicnon-parametricway,whichhas
iesthatbelongtothefirstandsecondparadigmsarecommitted beendemonstratedthatitmaysufferfrominstabilityissues[14].
toheterogeneousproblems,suchasheterogeneousnetworkem- Allthesemethodsdonotleveragethepowerofneuralnetworksto
beddingmethods[8,44]andheterogeneousGNNs[46],existing betterrepresentnetworks.
end-to-endunsupervisedcommunitydetectionapproachesthatare
developedforheterogeneousnetworksarestillrare.
2.2 BipartiteNetworkRepresentationLearning
Inviewoftheabovechallenges,inthispaper,weproposean
end-to-endunsupervisedlearningframeworkforbipartitenetwork NetworkRepresentationLearning,knownasNRL,aimstolearn
communitydetection.Specifically,weextendbothspectraland low-dimensionaldensevectorrepresentationsofnetworkcompo-
spatialgraphconvolutionoperatorstobipartitescenariosfornode nents,suchasnodes.NRLfacilitatestheapplicationofgraphmining
featureencoding.Structuralandsemanticinformationwillbesimul- algorithmsonseveraldownstreamgraphtasks,especiallyasgraph
taneouslyaggregatedintorepresentationvectors.Todirectlyfulfill neuralnetworkmodelsarebecomingmoreandmorepowerfulin
theend-goal,theencodedfeaturesareutilizedtoproducetwonode- thefieldofgraphrepresentation.Asbipartitestructurehasitsown
communityassignmentmatrices.ByleveragingBarber’sbipartite particularsymmetrictopology,severalstudiesconcentrateonthe
modularitydefinition,ageneralizedspectralproblemisformulated representationofbipartitenetworks.
foroptimization.Inaddition,twocollapsedregularizationtermsare Gaoetal.[13]proposedBiNE,anetworkembeddingmethod
usedtoconstraintherelaxedassignmentmatricestoensureinfor- particularlydevelopedforbipartitestructure.BiNEtriestomodel
mativeoutputs.End-to-endlearningcanbeachievedbyoptimizing implicitrelationsbyfirstprojectingabipartitegraphintotwouni-
aunifiedlossfunctionwithrespecttoneuralnetworkparameters partiteones,andthenperformingrandomwalkstogeneratenode
usinggradientdescent.Weadoptthreedifferentclassesofdatasets sequencesascorporaforembeddinglearning.However,thisone-
formodelvalidation,including6unlabeledbipartitenetworks,3 modeprojectionissometimesproblematicwhenappliedtobipartite
networks with ground truth labels, and 3 relatively large-scale networks[9,17].Inaddition,BiNEdoesnotleveragethepowerof
datasets.Comparedto3classicand3deeplearning-basedmethods, deepneuralnetworkinrepresentationlearning.
extensiveexperimentsareconductedtodemonstratetheefficacyof AsGNNshaveshowntheirpowerinnetworkembedding,many
theproposedmethods.Inaddition,wealsovalidatethescalability studieshavedevotedthemselvestorepresentingheterogeneous
ofoursampling-basedconvolutionmethodonlarge-scaledatasets. networksusingGNNs[44].Asbipartitestructureisaspecialtype
Themaincontributionscanbesummarizedasfollows, ofheterogeneousnetworks,theseheterogeneousGNNs,suchas
HAN[43],aheterogeneousextensionofGAT[41],areapplicable
• Weextendbothspectralandspatialconvolutionoperatorsto tobipartitenetworks.Amongthem,thelatestMAGNNmethod
bipartitenetworks.Andanovellossfunctionthatinvolvesa [12]showsstate-of-the-artperformance.MAGNNallowstheinclu-
bipartitemodularitytermandtwocollapsedregularizerson sionofnodefeaturesintometapath-basedlearning.Anditshows
assignmentmatricesisformulatedforend-to-endlearning. goodperformanceonseveraltasksusingrepresentationvectors
2712

End-to-endModularity-basedCommunityCo-partitioninBipartiteNetworks CIKM’22,October17–21,2022,Atlanta,GA,USA
ofheterogeneousnetworks.However,MAGNNcanonlyprovidea haslongbeenproved.Modularitymeasuresthedifferencebetween
pipelinemannertofulfilldownstreamtaskssuchnodeclustering. theactualnumberofedgeswithincommunitiesandtheexpected
|                         |     |     |     |     |     |     | number                         | in        | an randomized |     | network    | with       | equivalent number | of  |
| ----------------------- | --- | --- | --- | --- | --- | --- | ------------------------------ | --------- | ------------- | --- | ---------- | ---------- | ----------------- | --- |
| 2.3 DeepGraphClustering |     |     |     |     |     |     | nodesanddistributionofdegrees. |           |               |     |            |            |                   |     |
|                         |     |     |     |     |     |     | For                            | bipartite | networks,     | a   | particular | definition | of modularity,    |     |
Deepneuralnetworkshavelongbeenutilizedfornodecluster-
namelyBarber’smodularity[2],isproposedtoevaluatethequal-
ingtasks.However,mostexistingmethodsoperateinapipeline
|     |     |     |     |     |     |     | ity of | co-partition | of  | two types | of  | nodes | into a common | set of |
| --- | --- | --- | --- | --- | --- | --- | ------ | ------------ | --- | --------- | --- | ----- | ------------- | ------ |
manner:theembeddingvectorsofnodesarelearnedatfirst,and
communities.Barber’sbipartitemodularityisdefinedasfollows,
thentheyarefedintosomeoff-the-shelfclusteringalgorithms.For
i n s t a n c e, S h a h a m e t a l .[ 3 6 ] i n t r od u c e d a d e e p le a r n i n g m et h o d t o 1 (cid:88)N (cid:88)M k idj
|     |     |     |     |     |     |     |     |     | QB = |     | (Bij − | )δ(c | u,cv ) | (1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | ------ | ---- | ------ | --- |
s p e c t ra l cl u s te r i ng . T h e p r o p o s e d S p e c tr al N e t m o d e l i s ab le t o m a p i j
|     |     |     |     |     |     |     |     |     | m   | i=1j=1 |     | m   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------ | --- | --- | --- | --- |
high-dimensionalrelationaldatatoembeddings,andthenadoptsk-
meansforclustering.Thoughitoutperformsseveraldeeplearning- ∈RN×M
|     |     |     |     |     |     |     | wheremisthenumberofedges,Bij |     |     |     |     |     | indicatestheconnec- |     |
| --- | --- | --- | --- | --- | --- | --- | ---------------------------- | --- | --- | --- | --- | --- | ------------------- | --- |
basedclusteringapproaches,comparedtoend-to-endlearning,it tionsbetweenU andV,ki anddj arethedegreesofnodeui and
requiresredundantefforttodoreasoning,modeloptimizationand vj,respectively,andc u andcv indicatethecommunityindexofui
|     |     |     |     |     |     |     |     |     |     | i   | j   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
parametertuning.Nazietal.[30]proposedGAP,anend-to-end andvj,respectively.
methodforgraphpartitioning.Thisisdonebydirectlyformulating
|     |     |     |     |     |     |     | Generallyspeaking,alargervalueofQB |     |     |     |     |     | indicatesabetterco- |     |
| --- | --- | --- | --- | --- | --- | --- | ---------------------------------- | --- | --- | --- | --- | --- | ------------------- | --- |
thenormalizedcutproblemasthelossfunction.Tsitsulinetal.[38]
partitionofbipartitenodes.Weadoptthisqualitymetrictoevaluate
proposedDMoNforgraphclusteringusingamodularity-basedob- ourmodelingframework.
jectiveforend-to-endlearning.ItusesGCNsforembeddingextrac-
tion,andthemodularity-basedlossfunctionisdirectlyoptimized 4 METHODOLOGY
withrespecttothenetworkparametersincludingGCNs.However,
Inthissection,weintroducethedetailsoftheproposedend-to-end
alltheabove-mentionedend-to-enddeepclusteringmethodsdo
communityco-partitionframework.
nottakenetworkheterogeneityintoconsideration.
|     |     |     |     |     |     |     | 4.1 | FeatureEncodingNetwork |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- |
3 PRELIMINARIES
Akeycomponentinourend-to-endclusteringframeworkistherep-
3.1 ProblemStatement resentationofnodesinbipartitenetworks.Inviewofthesuccessof
ABipartiteGraphG =(U,V,XU ,XV ,E)isdefinedasfollows: GCN,first,weaimtousespectralgraphconvolutionoperatorstoen-
B
U ={ui,i =1,2,...,N}andV ={vj,j =1,2,...,M}arethesets codebothstructuralandsemanticfeaturesofnodes.However,most
graphconvolutionoperatorsareproposedeitherforuni-partite
| oftwodifferenttypesofnodes.ThesizeofeachsetisN |     |     |     |     | andM,re- |     |     |     |     |     |     |     |     |     |
| ---------------------------------------------- | --- | --- | --- | --- | -------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
∈RN×PandXV ∈RM×QdenotetheP-dimensional networks,orheterogeneousnetworkswherenodessharethesame
spectively.XU
featuredimensions[48].Inthispaper,weproposeacoupledgraph
| featuresofnodesinU |     | andtheQ-dimensionalfeaturesofnodesin |     |     |     |     |     |     |     |     |     |     |     |     |
| ------------------ | --- | ------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
convolutionoperatorforbipartitenetworks.
| V,respectively.E | ⊆U  | ×V isthesetofedgesthatareonlyallowed |     |     |     |     |     |     |     |     |     |     |     |     |
| ---------------- | --- | ------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
toconnectdifferenttypesofnodes. Theoriginalgraphconvolutionoperator∗ G usedbyGCNis
definedintheFourierdomain,suchthatasignalmatrixXisfiltered
| The task          | of community |     | detection  | in  | a bipartite graph | G B, |     |                  |     |        |     |     |     |     |
| ----------------- | ------------ | --- | ---------- | --- | ----------------- | ---- | --- | ---------------- | --- | ------ | --- | --- | --- | --- |
|                   |              | =   | K          | =   | ∪K                |      | byд | parameterizedbyθ |     | as[23] |     |     |     |     |
| is a co-partition | ofU          | ∪   | =1 Ui andV |     | j=1 Vj, whereK    | is a |     | θ                |     |        |     |     |     |     |
i
commonnumberofcommunitiesforbothU andV.Thereareno д ∗ GX =UTд (Λ)UTX (2)
|                                         |     |          |     |          |                 |     |        |                                                  |     | θ   |     | θ   |     |     |
| --------------------------------------- | --- | -------- | --- | -------- | --------------- | --- | ------ | ------------------------------------------------ | --- | --- | --- | --- | --- | --- |
| edgesconnectingpairsofnodeswithineachUi |     |          |     |          | andVj,orbetween |     |        |                                                  |     |     |     |     |     |     |
|                                         |     |          |     |          |                 |     | whereU | istheeigenvectormatrixofthenormalizedgraphLapla- |     |     |     |     |     |     |
|                                         |     | (cid:44) |     | (cid:44) |                 |     |        |                                                  |     |     |     |     |     |     |
any pair ofUi,U k ,i k orVj,V k ,j k. Instead, a reasonable cianL=I−D−1/2AD−1/2,andΛisthediagonalmatrixofeigenvec-
co-partitionwillresultindenseconnectionsbetweennodesinUi
torsofL.Usingafirst-orderChebyshevpolynomialapproximation,
| anditscounterpartVj,i |     | =   | j.WedefineCU |     | ∈ RN×K andCV | ∈   |     |     |     |     |     |     |     |     |
| --------------------- | --- | --- | ------------ | --- | ------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Eq.(2)canbesimplifiedas
| RM×K astwonode-communityassignmentmatricesforU |     |     |     |        |              | andV, |     |     |     |          |     |      |      |     |
| ---------------------------------------------- | --- | --- | --- | ------ | ------------ | ----- | --- | --- | --- | -------- | --- | ---- | ---- | --- |
|                                                |     |     |     |        |              |       |     |     |     | ≈θ(I+D−1 |     |      | 1    |     |
|                                                |     |     | ={c | }andCV | ={c }cantake |       |     |     | д ∗ | GX       |     | 2AD− | 2 )X | (3) |
| respectively.EachelementofCU                   |     |     |     | ik     | jk           |       |     |     | θ   |          |     |      |      |     |
binaryvalues0or1,whichindicateswhetherornotthisparticular Thislinearmodelprovidesafeasiblewaytoefficientlycarryout
nodei orj isassignedtocommunityk.Formally,weintroduce graphconvolutionsbyneuralnetworklayers,whichcanbestacked
| hereagraphpartitionfunction |     |     | F   | : U ∪V | (cid:55)→ {1,2,...,K} | that |     |     |     |     |     |     |     |     |
| --------------------------- | --- | --- | --- | ------ | --------------------- | ---- | --- | --- | --- | --- | --- | --- | --- | --- |
consecutively,
| mapseachnodeinG |     | totheindexofapartition.Weaimtofinda |     |     |     |     |     |     |     | X(t+1) |                |     |     |     |
| --------------- | --- | ----------------------------------- | --- | --- | --- | --- | --- | --- | --- | ------ | -------------- | --- | --- | --- |
|                 |     | B                                   |     |     |     |     |     |     |     |        | =σ(AˆX(t)W(t)) |     |     | (4) |
reasonableF.
|                                  |     |     |     |     |     |     | whereW(t)    |     |               |        |     |            | layer,Aˆ            | =   |
| -------------------------------- | --- | --- | --- | --- | --- | --- | ------------ | --- | ------------- | ------ | --- | ---------- | ------------------- | --- |
|                                  |     |     |     |     |     |     |              |     | is the weight | matrix |     | of thet-th | hidden              |     |
|                                  |     |     |     |     |     |     | D˜−1 2A˜D˜−1 |     |               |        |     | =(cid:80)  |                     |     |
|                                  |     |     |     |     |     |     |              |     | withA˜ =A+I   | andD˜  |     | A˜         | ij,andσ denotessome |     |
| 3.2 Co-partitionEvaluationMetric |     |     |     |     |     |     |              | 2   |               |        | ii  | j          |                     |     |
nonlinearactivationfunctionsuchasReLU.
Toovercomethedemeritsofspectralpartitioningorgraph-cut-
Toextendtheconvolutionoperatortobipartitestructure,we
basedmethodsforcommunitydetection,modularity[31]ispro-
formulatetwocoupledoperatorsforcorrespondingdifferenttypes
posedasametrictoevaluatethequalityofcommunitypartitions. ofnodes.Formally,theadjacencymatrixofabipartitegraphcan
| Thoughmodularityhassomelimitations,suchasresolutionlimits |     |     |     |     |     |     | bewrittenas |     |     |     |          |          |     |     |
| --------------------------------------------------------- | --- | --- | --- | --- | --- | --- | ----------- | --- | --- | --- | -------- | -------- | --- | --- |
|                                                           |     |     |     |     |     |     |             |     |     |     | (cid:32) | (cid:33) |     |     |
[11],arguably,itisstillthemostpopularqualitymeasureforcom- 0N B
A=
munitydetectionoverthepastdozenyears.Anditseffectiveness BT 0M
2713

CIKM’22,October17–21,2022,Atlanta,GA,USA CangqiZhouetal.
andthenapplyinganon-linearactivationtoyieldtherepresenta-
X<latexit sha1_base64="n/+j+bKntuzFb/3FdnEx5+E/Fdc=">AAAB6nicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeiF48V7Qe0oWy2m3bpZhN2J0IJ/QlePCji1V/kzX/jts1BWx8MPN6bYWZekEhh0HW/ncLa+sbmVnG7tLO7t39QPjxqmTjVjDdZLGPdCajhUijeRIGSdxLNaRRI3g7GtzO//cS1EbF6xEnC/YgOlQgFo2ilh04/7ZcrbtWdg6wSLycVyNHol796g5ilEVfIJDWm67kJ+hnVKJjk01IvNTyhbEyHvGupohE3fjY/dUrOrDIgYaxtKSRz9fdERiNjJlFgOyOKI7PszcT/vG6K4bWfCZWkyBVbLApTSTAms7/JQGjOUE4soUwLeythI6opQ5tOyYbgLb+8SloXVe+yWruvVeo3eRxFOIFTOAcPrqAOd9CAJjAYwjO8wpsjnRfn3flYtBacfOYY/sD5/AFE7o3N</latexit> u H<latexit sha1_base64="VJyVja2GkRq65RO+HnSJQersUM8=">AAAB7HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeilx4rmFpoY9lsJ+3SzSbsboRS+hu8eFDEqz/Im//GbZuDtj4YeLw3w8y8MBVcG9f9dgpr6xubW8Xt0s7u3v5B+fCopZNMMfRZIhLVDqlGwSX6hhuB7VQhjUOBD+HoduY/PKHSPJH3ZpxiENOB5BFn1FjJb/SyR69XrrhVdw6ySrycVCBHs1f+6vYTlsUoDRNU647npiaYUGU4EzgtdTONKWUjOsCOpZLGqIPJ/NgpObNKn0SJsiUNmau/JyY01noch7Yzpmaol72Z+J/XyUx0HUy4TDODki0WRZkgJiGzz0mfK2RGjC2hTHF7K2FDqigzNp+SDcFbfnmVtC6q3mW1dler1G/yOIpwAqdwDh5cQR0a0AQfGHB4hld4c6Tz4rw7H4vWgpPPHMMfOJ8/UcGOYA==</latexit> u 1 H<latexit sha1_base64="I+GcnUpMFFjLLZ4MpGaqQYL8tdA=">AAAB7HicbVBNTwIxEJ3FL8Qv1KOXRmLiiewSoh6JXjhi4gIJrKRbutDQdjdt14Rs+A1ePGiMV3+QN/+NBfag4EsmeXlvJjPzwoQzbVz32ylsbG5t7xR3S3v7B4dH5eOTto5TRahPYh6rbog15UxS3zDDaTdRFIuQ0044uZv7nSeqNIvlg5kmNBB4JFnECDZW8puD9LE2KFfcqrsAWideTiqQozUof/WHMUkFlYZwrHXPcxMTZFgZRjidlfqppgkmEzyiPUslFlQH2eLYGbqwyhBFsbIlDVqovycyLLSeitB2CmzGetWbi/95vdREN0HGZJIaKslyUZRyZGI0/xwNmaLE8KklmChmb0VkjBUmxuZTsiF4qy+vk3at6l1V6/f1SuM2j6MIZ3AOl+DBNTSgCS3wgQCDZ3iFN0c6L86787FsLTj5zCn8gfP5A1NFjmE=</latexit> u 2 C<latexit sha1_base64="kaUJD5eDKU465y0T3NFRFJjC5X0=">AAAB6nicbVBNS8NAEJ3Ur1q/qh69LBbBU0lE1GOxF48VTVtoQ9lsJ+3SzSbsboRS+hO8eFDEq7/Im//GbZuDtj4YeLw3w8y8MBVcG9f9dgpr6xubW8Xt0s7u3v5B+fCoqZNMMfRZIhLVDqlGwSX6hhuB7VQhjUOBrXBUn/mtJ1SaJ/LRjFMMYjqQPOKMGis91Ht+r1xxq+4cZJV4OalAjkav/NXtJyyLURomqNYdz01NMKHKcCZwWupmGlPKRnSAHUsljVEHk/mpU3JmlT6JEmVLGjJXf09MaKz1OA5tZ0zNUC97M/E/r5OZ6CaYcJlmBiVbLIoyQUxCZn+TPlfIjBhbQpni9lbChlRRZmw6JRuCt/zyKmleVL2r6uX9ZaV2m8dRhBM4hXPw4BpqcAcN8IHBAJ7hFd4c4bw4787HorXg5DPH8AfO5w/0YY2Y</latexit> U tioninthenextstep.ByrecurrentlyapplyingEq.(7),convolution
<latexit sha1_base64="KIBUPXdFc9jbwGmlyaMi3aNFjHE=">AAAB8nicbVDLSgMxFL1TX7W+qi7dBIvgqsxIUZdFNy5cVLAPmA4lk2ba0EwyJBmhDP0MNy4UcevXuPNvzLSz0NYDgcM595JzT5hwpo3rfjultfWNza3ydmVnd2//oHp41NEyVYS2ieRS9UKsKWeCtg0znPYSRXEcctoNJ7e5332iSjMpHs00oUGMR4JFjGBjJb8fYzMmmGf3s0G15tbdOdAq8QpSgwKtQfWrP5QkjakwhGOtfc9NTJBhZRjhdFbpp5ommEzwiPqWChxTHWTzyDN0ZpUhiqSyTxg0V39vZDjWehqHdjKPqJe9XPzP81MTXQcZE0lqqCCLj6KUIyNRfj8aMkWJ4VNLMFHMZkVkjBUmxrZUsSV4yyevks5F3busNx4ateZNUUcZTuAUzsGDK2jCHbSgDQQkPMMrvDnGeXHenY/FaMkpdo7hD5zPH4PzkWs=</latexit> operationsforbipartitenetworkscanbefulfilledfromlayertolayer.
U<latexit sha1_base64="jGnO3r1acxhB5ey6K8sAzv9JIt4=">AAAB6HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeiF48tmFpoQ9lsJ+3azSbsboRS+gu8eFDEqz/Jm//GbZuDtj4YeLw3w8y8MBVcG9f9dgpr6xubW8Xt0s7u3v5B+fCopZNMMfRZIhLVDqlGwSX6hhuB7VQhjUOBD+HoduY/PKHSPJH3ZpxiENOB5BFn1Fip6ffKFbfqzkFWiZeTCuRo9Mpf3X7CshilYYJq3fHc1AQTqgxnAqelbqYxpWxEB9ixVNIYdTCZHzolZ1bpkyhRtqQhc/X3xITGWo/j0HbG1Az1sjcT//M6mYmugwmXaWZQssWiKBPEJGT2NelzhcyIsSWUKW5vJWxIFWXGZlOyIXjLL6+S1kXVu6zWmrVK/SaPowgncArn4MEV1OEOGuADA4RneIU359F5cd6dj0VrwclnjuEPnM8ftBuM4g==</latexit> L Anoverviewofthespectralconvolutionoperatorwithinatwo
X<latexit sha1_base64="ZIU8KdF7RI3ebPMmio4vpoW+AJE=">AAAB6nicbVBNS8NAEJ3Ur1q/qh69LBbBU0lE1GPRi8eK9gPaUDbbTbt0swm7k0IJ/QlePCji1V/kzX/jts1BWx8MPN6bYWZekEhh0HW/ncLa+sbmVnG7tLO7t39QPjxqmjjVjDdYLGPdDqjhUijeQIGStxPNaRRI3gpGdzO/NebaiFg94SThfkQHSoSCUbTSY7s37pUrbtWdg6wSLycVyFHvlb+6/ZilEVfIJDWm47kJ+hnVKJjk01I3NTyhbEQHvGOpohE3fjY/dUrOrNInYaxtKSRz9fdERiNjJlFgOyOKQ7PszcT/vE6K4Y2fCZWkyBVbLApTSTAms79JX2jOUE4soUwLeythQ6opQ5tOyYbgLb+8SpoXVe+qevlwWand5nEU4QRO4Rw8uIYa3EMdGsBgAM/wCm+OdF6cd+dj0Vpw8plj+APn8wdGco3O</latexit> v H<latexit sha1_base64="nIWhA/m8pCoFL2RmjX6somhLVl8=">AAAB7HicbVBNTwIxEJ3FL8Qv1KOXRmLiiewaoh6JXjhi4gIJrKRbutDQbTdtl4Rs+A1ePGiMV3+QN/+NBfag4EsmeXlvJjPzwoQzbVz32ylsbG5t7xR3S3v7B4dH5eOTlpapItQnkkvVCbGmnAnqG2Y47SSK4jjktB2O7+d+e0KVZlI8mmlCgxgPBYsYwcZKfqM/efL65YpbdRdA68TLSQVyNPvlr95AkjSmwhCOte56bmKCDCvDCKezUi/VNMFkjIe0a6nAMdVBtjh2hi6sMkCRVLaEQQv190SGY62ncWg7Y2xGetWbi/953dREt0HGRJIaKshyUZRyZCSaf44GTFFi+NQSTBSztyIywgoTY/Mp2RC81ZfXSeuq6l1Xaw+1Sv0uj6MIZ3AOl+DBDdShAU3wgQCDZ3iFN0c4L86787FsLTj5zCn8gfP5A1NHjmE=</latexit> v 1 H<latexit sha1_base64="CG6nx6h5srdV10Q1rtYMLvGE8TY=">AAAB7HicbVBNTwIxEJ31E/EL9eilkZh4IruEqEeiF46YuEACK+mWLjS03U3bJSEbfoMXDxrj1R/kzX9jgT0o+JJJXt6bycy8MOFMG9f9djY2t7Z3dgt7xf2Dw6Pj0slpS8epItQnMY9VJ8Saciapb5jhtJMoikXIaTsc38/99oQqzWL5aKYJDQQeShYxgo2V/EZ/8lTtl8puxV0ArRMvJ2XI0eyXvnqDmKSCSkM41rrruYkJMqwMI5zOir1U0wSTMR7SrqUSC6qDbHHsDF1aZYCiWNmSBi3U3xMZFlpPRWg7BTYjverNxf+8bmqi2yBjMkkNlWS5KEo5MjGaf44GTFFi+NQSTBSztyIywgoTY/Mp2hC81ZfXSata8a4rtYdauX6Xx1GAc7iAK/DgBurQgCb4QIDBM7zCmyOdF+fd+Vi2bjj5zBn8gfP5A1TLjmI=</latexit> v 2 C<latexit sha1_base64="q754jjZiSZ11lM1X2PvA4vyQpS8=">AAAB6nicbVBNS8NAEJ3Ur1q/qh69LBbBU0lE1GOxF48V7Qe0oWy2m3bpZhN2J0IJ/QlePCji1V/kzX/jts1BWx8MPN6bYWZekEhh0HW/ncLa+sbmVnG7tLO7t39QPjxqmTjVjDdZLGPdCajhUijeRIGSdxLNaRRI3g7G9ZnffuLaiFg94iThfkSHSoSCUbTSQ73f6pcrbtWdg6wSLycVyNHol796g5ilEVfIJDWm67kJ+hnVKJjk01IvNTyhbEyHvGupohE3fjY/dUrOrDIgYaxtKSRz9fdERiNjJlFgOyOKI7PszcT/vG6K4Y2fCZWkyBVbLApTSTAms7/JQGjOUE4soUwLeythI6opQ5tOyYbgLb+8SloXVe+qenl/Wand5nEU4QRO4Rw8uIYa3EEDmsBgCM/wCm+OdF6cd+dj0Vpw8plj+APn8wf15Y2Z</latexit> V layerfeatureencodingnetworkisshowninFigure1.Thevariables
andparametersfortwoparallelencodingproceduresarecoupled.
D<latexit sha1_base64="A2PXSfBoJ1jcUQQgRZhq1MAPF+8=">AAAB8nicbVBNS8NAEN3Ur1q/qh69LBbBU0mkqMeiHjxWsB+QhrLZbNqlm92wOxFK6M/w4kERr/4ab/4bt20O2vpg4PHeDDPzwlRwA6777ZTW1jc2t8rblZ3dvf2D6uFRx6hMU9amSijdC4lhgkvWBg6C9VLNSBIK1g3HtzO/+8S04Uo+wiRlQUKGksecErCS3wcuIpbfTQfZoFpz6+4ceJV4BamhAq1B9asfKZolTAIVxBjfc1MIcqKBU8GmlX5mWEromAyZb6kkCTNBPj95is+sEuFYaVsS8Fz9PZGTxJhJEtrOhMDILHsz8T/PzyC+DnIu0wyYpItFcSYwKDz7H0dcMwpiYgmhmttbMR0RTSjYlCo2BG/55VXSuah7l/XGQ6PWvCniKKMTdIrOkYeuUBPdoxZqI4oUekav6M0B58V5dz4WrSWnmDlGf+B8/gCKQ5Fv</latexit>˜ u M <latexit sha1_base64="EKjLuzuz7tJ1gAIqw+XXyXwtckE=">AAAB/3icbVDLSsNAFJ3UV62vqODGzWARXJVEirosunEjVLAPaGKYTCft0MkkzEMoMQt/xY0LRdz6G+78GydtF9p6YOBwzr3MuSdMGZXKcb6t0tLyyupaeb2ysbm1vWPv7rVlogUmLZywRHRDJAmjnLQUVYx0U0FQHDLSCUdXhd95IELShN+pcUr8GA04jShGykiBfeDFSA0xYtlNfp9pTyVQ54ET2FWn5kwAF4k7I1UwQzOwv7x+gnVMuMIMSdlznVT5GRKKYkbyiqclSREeoQHpGcpRTKSfTfLn8NgofRglwjyu4ET9vZGhWMpxHJrJIq2c9wrxP6+nVXThZ5SnWhGOpx9FmkFzZVEG7FNBsGJjQxAW1GSFeIgEwspUVjEluPMnL5L2ac09q9Vv69XG5ayOMjgER+AEuOAcNMA1aIIWwOARPINX8GY9WS/Wu/UxHS1Zs5198AfW5w8y6pY5</latexit> u 0! u 4.2 ScalabilitytoLargeGraphs
H<latexit sha1_base64="zmme0Q77mwfHqUqe07COd08geTk=">AAAB7HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeilx4rmFpoY9lsJ+3SzSbsboRS+hu8eFDEqz/Im//GbZuDtj4YeLw3w8y8MBVcG9f9dgpr6xubW8Xt0s7u3v5B+fCopZNMMfRZIhLVDqlGwSX6hhuB7VQhjUOBD+HoduY/PKHSPJH3ZpxiENOB5BFn1FjJb/SyR7dXrrhVdw6ySrycVCBHs1f+6vYTlsUoDRNU647npiaYUGU4EzgtdTONKWUjOsCOpZLGqIPJ/NgpObNKn0SJsiUNmau/JyY01noch7Yzpmaol72Z+J/XyUx0HUy4TDODki0WRZkgJiGzz0mfK2RGjC2hTHF7K2FDqigzNp+SDcFbfnmVtC6q3mW1dler1G/yOIpwAqdwDh5cQR0a0AQfGHB4hld4c6Tz4rw7H4vWgpPPHMMfOJ8/UD2OXw==</latexit> 0 W<latexit sha1_base64="uWoCdAIFt3C8Bl3IziAEhVBYCU0=">AAAB7HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeiF48V7Ae0sWy2m3bpZhN2J0IJ/Q1ePCji1R/kzX/jts1BWx8MPN6bYWZekEhh0HW/ncLa+sbmVnG7tLO7t39QPjxqmTjVjDdZLGPdCajhUijeRIGSdxLNaRRI3g7GtzO//cS1EbF6wEnC/YgOlQgFo2ilZrufPrr9csWtunOQVeLlpAI5Gv3yV28QszTiCpmkxnQ9N0E/oxoFk3xa6qWGJ5SN6ZB3LVU04sbP5sdOyZlVBiSMtS2FZK7+nshoZMwkCmxnRHFklr2Z+J/XTTG89jOhkhS5YotFYSoJxmT2ORkIzRnKiSWUaWFvJWxENWVo8ynZELzll1dJ66LqXVZr97VK/SaPowgncArn4MEV1OEOGtAEBgKe4RXeHOW8OO/Ox6K14OQzx/AHzucPZzWObg==</latexit> 0 H<latexit sha1_base64="VJyVja2GkRq65RO+HnSJQersUM8=">AAAB7HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeilx4rmFpoY9lsJ+3SzSbsboRS+hu8eFDEqz/Im//GbZuDtj4YeLw3w8y8MBVcG9f9dgpr6xubW8Xt0s7u3v5B+fCopZNMMfRZIhLVDqlGwSX6hhuB7VQhjUOBD+HoduY/PKHSPJH3ZpxiENOB5BFn1FjJb/SyR69XrrhVdw6ySrycVCBHs1f+6vYTlsUoDRNU647npiaYUGU4EzgtdTONKWUjOsCOpZLGqIPJ/NgpObNKn0SJsiUNmau/JyY01noch7Yzpmaol72Z+J/XyUx0HUy4TDODki0WRZkgJiGzz0mfK2RGjC2hTHF7K2FDqigzNp+SDcFbfnmVtC6q3mW1dler1G/yOIpwAqdwDh5cQR0a0AQfGHB4hld4c6Tz4rw7H4vWgpPPHMMfOJ8/UcGOYA==</latexit> 1
u u u
V<latexit sha1_base64="r4s4yN2ZOVvwxu5Osn/35uzzJpY=">AAAB6HicbVBNS8NAEJ3Ur1q/qh69LBbBU0mkqMeiF48t2FpoQ9lsJ+3azSbsboQS+gu8eFDEqz/Jm//GbZuDtj4YeLw3w8y8IBFcG9f9dgpr6xubW8Xt0s7u3v5B+fCoreNUMWyxWMSqE1CNgktsGW4EdhKFNAoEPgTj25n/8IRK81jem0mCfkSHkoecUWOlZrtfrrhVdw6ySrycVCBHo1/+6g1ilkYoDRNU667nJsbPqDKcCZyWeqnGhLIxHWLXUkkj1H42P3RKzqwyIGGsbElD5urviYxGWk+iwHZG1Iz0sjcT//O6qQmv/YzLJDUo2WJRmApiYjL7mgy4QmbExBLKFLe3EjaiijJjsynZELzll1dJ+6LqXVZrzVqlfpPHUYQTOIVz8OAK6nAHDWgBA4RneIU359F5cd6dj0VrwclnjuEPnM8ftZ+M4w==</latexit> B<latexit sha1_base64="nHV6ZkUj2uHQz28RjqNxNOP9tOc=">AAAB6HicbVDLTgJBEOzFF+IL9ehlIjHxRHYNUY8ELx4hkUcCGzI79MLI7OxmZtaEEL7AiweN8eonefNvHGAPClbSSaWqO91dQSK4Nq777eQ2Nre2d/K7hb39g8Oj4vFJS8epYthksYhVJ6AaBZfYNNwI7CQKaRQIbAfju7nffkKleSwfzCRBP6JDyUPOqLFSo9YvltyyuwBZJ15GSpCh3i9+9QYxSyOUhgmqdddzE+NPqTKcCZwVeqnGhLIxHWLXUkkj1P50ceiMXFhlQMJY2ZKGLNTfE1MaaT2JAtsZUTPSq95c/M/rpia89adcJqlByZaLwlQQE5P512TAFTIjJpZQpri9lbARVZQZm03BhuCtvrxOWldl77pcaVRK1VoWRx7O4BwuwYMbqMI91KEJDBCe4RXenEfnxXl3PpatOSebOYU/cD5/AJdPjM8=</latexit> D<latexit sha1_base64="A2PXSfBoJ1jcUQQgRZhq1MAPF+8=">AAAB8nicbVBNS8NAEN3Ur1q/qh69LBbBU0mkqMeiHjxWsB+QhrLZbNqlm92wOxFK6M/w4kERr/4ab/4bt20O2vpg4PHeDDPzwlRwA6777ZTW1jc2t8rblZ3dvf2D6uFRx6hMU9amSijdC4lhgkvWBg6C9VLNSBIK1g3HtzO/+8S04Uo+wiRlQUKGksecErCS3wcuIpbfTQfZoFpz6+4ceJV4BamhAq1B9asfKZolTAIVxBjfc1MIcqKBU8GmlX5mWEromAyZb6kkCTNBPj95is+sEuFYaVsS8Fz9PZGTxJhJEtrOhMDILHsz8T/PzyC+DnIu0wyYpItFcSYwKDz7H0dcMwpiYgmhmttbMR0RTSjYlCo2BG/55VXSuah7l/XGQ6PWvCniKKMTdIrOkYeuUBPdoxZqI4oUekav6M0B58V5dz4WrSWnmDlGf+B8/gCKQ5Fv</latexit>˜ uD<latexit sha1_base64="Ce64TADW3ZJryTivtJH4Ja3RkpM=">AAAB8nicbVBNS8NAEN3Ur1q/qh69LBbBU0lE1GNRDx4r2A9IQ9lsNu3SzW7YnRRK6M/w4kERr/4ab/4bt20O2vpg4PHeDDPzwlRwA6777ZTW1jc2t8rblZ3dvf2D6uFR26hMU9aiSijdDYlhgkvWAg6CdVPNSBIK1glHdzO/M2bacCWfYJKyICEDyWNOCVjJ7wEXEcvvp/1xv1pz6+4ceJV4BamhAs1+9asXKZolTAIVxBjfc1MIcqKBU8GmlV5mWEroiAyYb6kkCTNBPj95is+sEuFYaVsS8Fz9PZGTxJhJEtrOhMDQLHsz8T/PzyC+CXIu0wyYpItFcSYwKDz7H0dcMwpiYgmhmttbMR0STSjYlCo2BG/55VXSvqh7V/XLx8ta47aIo4xO0Ck6Rx66Rg30gJqohShS6Bm9ojcHnBfn3flYtJacYuYY/YHz+QOLx5Fw</latexit>˜ v M
<latexit sha1_base64="aE86WB/5oJvyIO6hsMZWYamjr0s=">AAAB/3icbVDLSsNAFL3xWesrKrhxEyyCq5JIUZdFN26ECvYBTQyT6aQdOpmEmUmhxCz8FTcuFHHrb7jzb5y2WWjrgYHDOfcy554gYVQq2/42lpZXVtfWSxvlza3tnV1zb78l41Rg0sQxi0UnQJIwyklTUcVIJxEERQEj7WB4PfHbIyIkjfm9GifEi1Cf05BipLTkm4duhNQAI5bd5g/ZyFWxlea+7ZsVu2pPYS0SpyAVKNDwzS+3F+M0IlxhhqTsOnaivAwJRTEjedlNJUkQHqI+6WrKUUSkl03z59aJVnpWGAv9uLKm6u+NDEVSjqNAT07SynlvIv7ndVMVXnoZ5UmqCMezj8KUWfrKSRlWjwqCFRtrgrCgOquFB0ggrHRlZV2CM3/yImmdVZ3zau2uVqlfFXWU4AiO4RQcuIA63EADmoDhEZ7hFd6MJ+PFeDc+ZqNLRrFzAH9gfP4ANHaWOg==</latexit> v 0! u T
ce
h
n
e
c
G
y
C
m
N
a
-
t
b
ri
a
x
se
is
d
k
e
n
n
o
c
w
od
n
in
a
g
nd
fra
s
m
to
e
r
w
ed
or
d
k
ur
r
i
e
n
q
g
ui
e
r
v
e
e
s
r
t
y
ha
e
t
po
th
c
e
h
f
o
u
f
ll
le
a
a
d
r
j
n
a
-
-
G <latexit sha1_base64="ikBFfAqpnuGwiC8AEIFRBtNe9LI=">AAAB9HicbVDLSgMxFL1TX7W+qi7dBIvgqsyIqMtSF7qsYB/QDiWTZtrQTDImmUIZ+h1uXCji1o9x59+YaWehrQcCh3Pu5Z6cIOZMG9f9dgpr6xubW8Xt0s7u3v5B+fCopWWiCG0SyaXqBFhTzgRtGmY47cSK4ijgtB2MbzO/PaFKMykezTSmfoSHgoWMYGMlvxdhMyKYp3ezfr1frrhVdw60SrycVCBHo1/+6g0kSSIqDOFY667nxsZPsTKMcDor9RJNY0zGeEi7lgocUe2n89AzdGaVAQqlsk8YNFd/b6Q40noaBXYyC6mXvUz8z+smJrzxUybixFBBFofChCMjUdYAGjBFieFTSzBRzGZFZIQVJsb2VLIleMtfXiWti6p3Vb18uKzU6nkdRTiBUzgHD66hBvfQgCYQeIJneIU3Z+K8OO/Ox2K04OQ7x/AHzucPw6iSGw==</latexit> B H<latexit sha1_base64="XUjIK2h5ly6AM3OzxbYOYSKFj90=">AAAB7HicbVBNTwIxEJ3FL8Qv1KOXRmLiiewaoh6JXjhi4gIJrKRbutDQbTdtl4Rs+A1ePGiMV3+QN/+NBfag4EsmeXlvJjPzwoQzbVz32ylsbG5t7xR3S3v7B4dH5eOTlpapItQnkkvVCbGmnAnqG2Y47SSK4jjktB2O7+d+e0KVZlI8mmlCgxgPBYsYwcZKfqM/eXL75YpbdRdA68TLSQVyNPvlr95AkjSmwhCOte56bmKCDCvDCKezUi/VNMFkjIe0a6nAMdVBtjh2hi6sMkCRVLaEQQv190SGY62ncWg7Y2xGetWbi/953dREt0HGRJIaKshyUZRyZCSaf44GTFFi+NQSTBSztyIywgoTY/Mp2RC81ZfXSeuq6l1Xaw+1Sv0uj6MIZ3AOl+DBDdShAU3wgQCDZ3iFN0c4L86787FsLTj5zCn8gfP5A1HDjmA=</latexit> 0 M <latexit sha1_base64="LsOOINreTs0TNqB6hrdjTL+YuhM=">AAAB/3icbVDLSsNAFL3xWesrKrhxEyyCq5JIUZdFN26ECvYBTQyT6aQdOpmEmUmhxCz8FTcuFHHrb7jzb5y2WWjrgYHDOfcy554gYVQq2/42lpZXVtfWSxvlza3tnV1zb78l41Rg0sQxi0UnQJIwyklTUcVIJxEERQEj7WB4PfHbIyIkjfm9GifEi1Cf05BipLTkm4duhNQAI5bd5g9Z6qrYGuW+7ZsVu2pPYS0SpyAVKNDwzS+3F+M0IlxhhqTsOnaivAwJRTEjedlNJUkQHqI+6WrKUUSkl03z59aJVnpWGAv9uLKm6u+NDEVSjqNAT07SynlvIv7ndVMVXnoZ5UmqCMezj8KUWfrKSRlWjwqCFRtrgrCgOquFB0ggrHRlZV2CM3/yImmdVZ3zau2uVqlfFXWU4AiO4RQcuIA63EADmoDhEZ7hFd6MJ+PFeDc+ZqNLRrFzAH9gfP4ANHGWOg==</latexit> u 0! v W<latexit sha1_base64="QX/zrNkJOVjevaT8gof0EqysxYE=">AAAB7HicbVBNS8NAEJ3Ur1q/qh69LBbBU0lE1GPRi8cKpi20sWy2m3bpZhN2J4VS+hu8eFDEqz/Im//GbZuDtj4YeLw3w8y8MJXCoOt+O4W19Y3NreJ2aWd3b/+gfHjUMEmmGfdZIhPdCqnhUijuo0DJW6nmNA4lb4bDu5nfHHFtRKIecZzyIKZ9JSLBKFrJb3ZHT263XHGr7hxklXg5qUCOerf81eklLIu5QiapMW3PTTGYUI2CST4tdTLDU8qGtM/blioacxNM5sdOyZlVeiRKtC2FZK7+npjQ2JhxHNrOmOLALHsz8T+vnWF0E0yESjPkii0WRZkkmJDZ56QnNGcox5ZQpoW9lbAB1ZShzadkQ/CWX14ljYuqd1W9fLis1G7zOIpwAqdwDh5cQw3uoQ4+MBDwDK/w5ijnxXl3PhatBSefOYY/cD5/AGi7jm8=</latexit> 0 H<latexit sha1_base64="nIWhA/m8pCoFL2RmjX6somhLVl8=">AAAB7HicbVBNTwIxEJ3FL8Qv1KOXRmLiiewaoh6JXjhi4gIJrKRbutDQbTdtl4Rs+A1ePGiMV3+QN/+NBfag4EsmeXlvJjPzwoQzbVz32ylsbG5t7xR3S3v7B4dH5eOTlpapItQnkkvVCbGmnAnqG2Y47SSK4jjktB2O7+d+e0KVZlI8mmlCgxgPBYsYwcZKfqM/efL65YpbdRdA68TLSQVyNPvlr95AkjSmwhCOte56bmKCDCvDCKezUi/VNMFkjIe0a6nAMdVBtjh2hi6sMkCRVLaEQQv190SGY62ncWg7Y2xGetWbi/953dREt0HGRJIaKshyUZRyZCSaf44GTFFi+NQSTBSztyIywgoTY/Mp2RC81ZfXSeuq6l1Xaw+1Sv0uj6MIZ3AOl+DBDdShAU3wgQCDZ3iFN0c4L86787FsLTj5zCn8gfP5A1NHjmE=</latexit> 1 i n n e g tw p o ro rk ce s. d I u n re t s h , is w s h u ic b h se l c im tio it n s , t w he e s p c r a o l p a o b s il e it t y o o e f x c t l e u n s d te t r h in e g ne in ig l h a b rg o e r
v v v
D<latexit sha1_base64="Ce64TADW3ZJryTivtJH4Ja3RkpM=">AAAB8nicbVBNS8NAEN3Ur1q/qh69LBbBU0lE1GNRDx4r2A9IQ9lsNu3SzW7YnRRK6M/w4kERr/4ab/4bt20O2vpg4PHeDDPzwlRwA6777ZTW1jc2t8rblZ3dvf2D6uFR26hMU9aiSijdDYlhgkvWAg6CdVPNSBIK1glHdzO/M2bacCWfYJKyICEDyWNOCVjJ7wEXEcvvp/1xv1pz6+4ceJV4BamhAs1+9asXKZolTAIVxBjfc1MIcqKBU8GmlV5mWEroiAyYb6kkCTNBPj95is+sEuFYaVsS8Fz9PZGTxJhJEtrOhMDQLHsz8T/PzyC+CXIu0wyYpItFcSYwKDz7H0dcMwpiYgmhmttbMR0STSjYlCo2BG/55VXSvqh7V/XLx8ta47aIo4xO0Ck6Rx66Rg30gJqohShS6Bm9ojcHnBfn3flYtJacYuYY/YHz+QOLx5Fw</latexit>˜ v M <latexit sha1_base64="1la6rsSAM2oWdYOpFfZI3/tU1+I=">AAAB/3icbVDLSsNAFL3xWesrKrhxEyyCq5JIUZdFN26ECvYBTQyT6aQdOpmEmUmhxCz8FTcuFHHrb7jzb5y2WWjrgYHDOfcy554gYVQq2/42lpZXVtfWSxvlza3tnV1zb78l41Rg0sQxi0UnQJIwyklTUcVIJxEERQEj7WB4PfHbIyIkjfm9GifEi1Cf05BipLTkm4duhNQAI5bd5g/ZyFWxNcp92zcrdtWewlokTkEqUKDhm19uL8ZpRLjCDEnZdexEeRkSimJG8rKbSpIgPER90tWUo4hIL5vmz60TrfSsMBb6cWVN1d8bGYqkHEeBnpyklfPeRPzP66YqvPQyypNUEY5nH4Ups/SVkzKsHhUEKzbWBGFBdVYLD5BAWOnKyroEZ/7kRdI6qzrn1dpdrVK/KuoowREcwyk4cAF1uIEGNAHDIzzDK7wZT8aL8W58zEaXjGLnAP7A+PwBNf2WOw==</latexit> v 0! v s c a o m m p m l u in n g it s y tr d a e t t e e g c y tio u n se in d l b a y rg G e r b a i p p h a S rt A it G e E ne m tw o o d r e k l s [1 b 8 y ] u t s o in e g nd a - c to as - c e a n d d -
inglyalternatingarchitecture.
Figure1:Anoverviewofthespectralconvolutionoperator.
Thegistofneighborsamplingisthat,thefeatureinformationly-
inginthek-hopneighborhoodaroundagivennodecanbesampled
WealsodefinethedegreematricesDu ∈RN×N andDv ∈RM×M atfirst,thenpropagated,andfinallyaggregatedfortherepresen-
fornodesindifferentpartsas tation of the central node. In a bipartite network, the odd-hop
(cid:88) (cid:88) neighborsarefromtheotherpartofthenetwork.Whiletheeven-
Du =diaд( B·j), Dv =diaд( Bi·)
hopneighborsarefromthesamepartofthenetwork.Toefficiently
j i accomplishsamplingbasedtraining,minibatchesofnodeswill
InspiredbytheMassagePassingNeuralNetwork(MPNN)model besampledandusedforoptimization.Inbipartitenetworks,both
[15],variousGNNscanbeunifiedintoacommonframework,in nodesinU andV shouldbeincludedineachminibatch.
whichmessageaggregationfunctionsMandnodeupdatefunctions Specifically,N 2k (u) ⊂U,N 2k+1 (u) ⊂V,N 2k (v) ⊂V,N 2k+1 (v) ⊂
U are iteratively carried out for node feature encoding. In the U,k = 1,2,... denote the set of even-hop neighbors, odd-hop
messageaggregationstep,therearetwosourcesofmessagesfora neighborsofanodeinU,andeven-hopneighbors,odd-hopneigh-
nodeinbipartitenetworks,1)thehiddenstateofthenodeitselfat borsofanodeinV,respectively.Forinstance,givenanodeu ∈U,
thecurrenttimestep,2)thehiddenstatesreceivedfromtheother thefeatureinformationlyinginthe1-hopneighborhoodwillbe
partofthenetworkatthecurrenttimestep,whicharedefined propagatedandaggregatedfornodeu,
as follows: For nodes inU, there are two message aggregation (cid:18) (cid:19)
functions h u (l+1) =σ W(l+1)·AGG(h u (l) ,{h v (l)}),v ∼N 1(u)
Mu→u =D˜−1Ht
t u u
M t v→u =D˜ u − 2 1 BD˜ v − 2 1 H v t (5) w la h ye e r re (i h te u ( r l a ) t d io e n n ) o , t t e h s e th sy e m h b id o d l e ∼ n d r e e n p o re te s s en sa ta m ti p o l n in o g f f n ro o m de a u se in t, t W he (l l + -t 1 h )
FornodesinV, istheparametermatrixofthe(l+1)-thlayer.Eachofthoseh (l) will
v
Mv→v =D˜−1Ht inturndependonthefeatureinformationofthe2-hopneighbors
t v v
(6) ofu,whichlieinthealternatingpartofthenetwork,i.e.,U again
whereD˜ u = Du +I
M
N,
t u
D
→
˜ v
v =
=
D
D
˜ v −
v
2 1
+
BT
IM
D˜ u −
,H
2 1 H
u t
u t
andH v t arethehid-
h
v
(l) =σ (cid:18) W(l)·AGG(h
v
(l−1) ,{h
u
(l
′
−1)}),u ′∼N 2(u) (cid:19)
denrepresentationmatricesofnodesetU andV attimestept, Intheabovetwoequations,AGGdenotestheaggregationfunction,
respectively,andH
u
0 =Xu,H
v
0 =Xv.Thismessageaggregation whichcanbeinstantiatedasvariousforms,suchastheelement-wise
approachtakesaccountofthetopologicalsymmetrypropertyof meanfunction.Inourspecificproblem,wealsoneedtodealwiththe
bipartitenetworks. inconsistencyofthefeaturedimensionsofdifferenttypesofnodes.
Intheupdatestep,sincethatthehiddenrepresentationsofnodes ThepreviouslymentionedlinearlayersWu andWv willbeused
inU andV mayhavedifferentdimensions,weintroducetwodif- againtoa)enabletheaggregationforfeatureswithinconsistent
ferentlinearlayersWt andWt totransformthemessages.And dimensions;b)maintaintheconsistencyofthefeaturedimension
u v
theseweightparametersaremutuallysharedbymessagefunctions foreverynodeduringtraining.Takingthemeanasanexample,
ofbothU andV,i.e.,Eq.(5)andEq.(6).Formally,updatefunctions AGGcanbedefinedas
forU and
H
V
t
a
+
r
1
e
←
defi
U
n
t
ed
=
a
σ
s
(
f
M
oll
u
ow
→
s
u
:
·Wt +Mv→u ·Wt)
MEAN({W
u
(l) h
u
(l)}∪{W
v
(l) h
v
(l) ,v ∼N 1(u)}) (8)
u u t u t v
Ht+1←Ut =σ(Mv→v ·Wt +Mu→v ·Wt) (7) ComparedtopreviousGCN-basedencodingframework,which
v v t v t u isaspectralgraphconvolutionapproach,thesampling-baseden-
Thisdefinitioncanbeenseenasfirstlyaggregatingthefeatures codingframeworkcanbeviewedasaspatialgraphconvolution
fromneighborsintheoppositepartofthenetwork,plusitsown approach.Bothapproacheswillbeadoptedandcomparedfornode
feature;andsecondly,transformingthemtoaconsistentdimension; featureencoding.
2714

End-to-endModularity-basedCommunityCo-partitioninBipartiteNetworks CIKM’22,October17–21,2022,Atlanta,GA,USA
4.3 End-to-endCommunityCo-partition Table1:Statisticsfordatasetswithoutgroundtruthlabels.
Afterlearningnoderepresentations,thechallengeofend-to-end
clusteringapproachboilsdowntolearnthenode-clusterassign- Dataset Type-1 Type-2 Edge Attr.Dim.
| mentmatricesCU |     | andCV | bywell-designedrepresentationandop- |     |     |     |     |     |        |        |        |     |
| -------------- | --- | ----- | ----------------------------------- | --- | --- | --- | --- | --- | ------ | ------ | ------ | --- |
|                |     |       |                                     |     |     |     |     | C-D | 14,965 | 11,185 | 50,202 |     |
timizationproceduresunderaneuralnetworkarchitecture.Wepro- C-G 9,430 7,322 30,320
posetorelaxthehard0/1constraintsandparameterizetheassign- C-S 3,189 1,509 6,033
|     |     |     |     |     |     |     | Unlabeled |     |     |     |     | 200 |
| --- | --- | --- | --- | --- | --- | --- | --------- | --- | --- | --- | --- | --- |
mentmatricesbyalinearlayerwiththeinputofthelastlayer’shid- G-D 7,508 7,314 25,133
denrepresentationsofnodes,andthenfollowedbyasoftmaxtrans- S-D 1,484 2,455 5,014
| formation,CU |     | = softmax(LL(Hu)) |     | andCV | = softmax(LL(Hv)), |     |     |     |     |       |        |     |
| ------------ | --- | ----------------- | --- | ----- | ------------------ | --- | --- | --- | --- | ----- | ------ | --- |
|              |     |                   |     |       |                    |     |     | S-G | 855 | 1,552 | 14,830 |     |
whereLLdenotesafully-connectedlinearlayerwithweightpa-
|           |                    |     |     |     |     |     |             | Coauthor | 14,134 | 41,176 | 91,187 | 300 |
| --------- | ------------------ | --- | --- | --- | --- | --- | ----------- | -------- | ------ | ------ | ------ | --- |
| rameterWL | ofproperdimension. |     |     |     |     |     |             |          |        |        |        |     |
|           |                    |     |     |     |     |     | Large-scale | Citation | 15,677 | 44,733 | 84,733 | 300 |
Aftertherepresentationoftheassignmentmatrices,weaimto
|     |     |     |     |     |     |     |     | OGBN-arXiv | 75,400 | 48,334 | 601,163 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | ---------- | ------ | ------ | ------- | --- |
formulateafeasibleoptimizationobjectiveforlearning.Recallthat
| t h e i - t h | c o lu m n | ci of th                                  | e n o d e - | c o m m u n i t y in d | ex i ng m a tr i | c e s C =       |                                                    |     |     |     |     |     |
| ------------- | ---------- | ----------------------------------------- | ----------- | ---------------------- | ---------------- | --------------- | -------------------------------------------------- | --- | --- | --- | --- | --- |
| (cid:16)      | (cid:17)   | (cid:16)                                  |             | (cid:17)               |                  | U               |                                                    |     |     |     |     |     |
| u             | u          | =                                         | v           | v                      |                  |                 | Table2:Statisticsfordatasetswithgroundtruthlabels. |     |     |     |     |     |
| c | . . .     | |c o       | rC V                                      | c | . . .   | | c in d i c a te s th | e m em b e r     | s h i p o fa ll |                                                    |     |     |     |     |     |
| 1             | K          |                                           | 1           | K                      |                  |                 |                                                    |     |     |     |     |     |
| nodesinU      | orV        | tothei-thcommunity.ThenBarber’smodularity |             |                        |                  |                 |                                                    |     |     |     |     |     |
definedinEq.(1)becomes Dataset Type-1 Type-2 Edge Attr.Dim. Label
|     |     |           |     |          |          |     |     | Citeseer | 1,237 742 | 1,665 | 3,703 | 6   |
| --- | --- | --------- | --- | -------- | -------- | --- | --- | -------- | --------- | ----- | ----- | --- |
|     |     | (cid:88)K |     | (cid:16) | (cid:17) |     |     |          |           |       |       |     |
= 1 u)TB˜c v = 1 TB˜CV Labeled C o ra 1 ,3 1 2 7 8 9 2 ,3 1 4 1 ,4 3 3 7
|     | QB  |     | (c  | Tr C |     | (9) |     |           |                 |         |              |     |
| --- | --- | --- | --- | ---- | --- | --- | --- | --------- | --------------- | ------- | ------------ | --- |
|     |     | m   | k   | k m  | U   |     |     | Pu b M ed | 1 3 ,4 2 4 3 ,4 | 5 5 1 8 | ,7 8 2 5 0 0 | 3   |
k=1
k idj.WeaimtomaximizethisQB
| whereB˜ | =Bij | −   |     |     | withrespect |     |     |     |     |     |     |     |
| ------- | ---- | --- | --- | --- | ----------- | --- | --- | --- | --- | --- | --- | --- |
ij m ComparedtominCut,thiscollapsedregularizationwillnotdomi-
| toCU andCV |     | parameterizedbyneuralnetworks. |     |     |     |     |     |     |     |     |     |     |
| ---------- | --- | ------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
However,directoptimizingthistracefunctionwilloftenleadtoa natethemodularityterm.
Aftertheencodingofnodesinbipartitenetworks,therepre-
deceptivelocaloptima,inwhichallnodesinbothpartsaretrivially
sentationofassignmentmatrices,andthecalculationoftheloss
assignedtoasinglecommunity.Therefore,severalregularization
function,thecommunitydetectiontaskinbipartitenetworkscan
terms,suchasminCutregularization,hasbeenproposedtopenal-
beaccomplishedbyobtainingtheoptimalassignmentmatricesvia
izelargeelementsinassignmentmatrices.Inaddition,toobtain
non-overlappedcommunityassignments,CU andCV arerequired stochasticgradientdescentinanend-to-endmanner.Wenamethis
|             |     |         |            |              | TCU    | =   | frameworkBiCoN. |     |     |     |     |     |
| ----------- | --- | ------- | ---------- | ------------ | ------ | --- | --------------- | --- | --- | --- | --- | --- |
| inescapably | to  | satisfy | orthogonal | constraints, | i.e.,C | IN  |                 |     |     |     |     |     |
U
| andC TCV | =IM.Inviewoftheissuesmentionedabove,previous |     |     |     |     |     |                          |     |     |     |     |     |
| -------- | -------------------------------------------- | --- | --- | --- | --- | --- | ------------------------ | --- | --- | --- | --- | --- |
| V        |                                              |     |     |     |     |     | 5 EXPERIMENTALEVALUATION |     |     |     |     |     |
studieshaveproposedseveralapproachestoregularizetheassign-
|     |     |     |     |     |     |     | 5.1 | Dataset |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ------- | --- | --- | --- | --- |
mentmatrices,byintroducinganorthogonalregularizationterm
intothelossfunctionsuchasthevariantsoftheFrobeniusnorm Foramorecomprehensiveevaluation,weadoptthreeclassesof
∥C TCU −IN ∥ [3],orapplyingsomeorthogonalizationprocedures datasets,includingunlabeled,labeled,andrelativelylarge-scale
| U   | F   |     |     |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
suchasCholeskydecomposition[36].However,theseprocedures data.Alldatasetsarerequiredtobeattributed,whichmeansthe
either break the feasibility of end-to-end learning, or show de- nodesareassociatedwithfeaturevectors.
gradedperformanceonsometasksduetotheoverlyrestrictive
|     |     |     |     |     |     |     | 5.1.1 | UnlabeledDatasets. | WeusethePubMeddatasetestablished |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ----- | ------------------ | -------------------------------- | --- | --- | --- |
hardconstraints.
byYangetal.[44]togenerateourownunlabeledbipartitenet-
InspiredbyTsitsulinetal.[38],weproposetousethecollapsed
worksforcommunityco-partition.PubMedisanonlinedatabaseof
| regularizationsforCU |     | andCV.ItisdefinedastheFrobeniusnorm |     |     |     |     |     |     |     |     |     |     |
| -------------------- | --- | ----------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
researcharticlesonlifesciencesandbiomedicaltopics.Theoriginal
ofthe(soft)countofnodesincommunities,
datasetisaheterogeneousnetworkcontainingfourtypesofnodes,
|     |     |     | (cid:16) | (cid:17) |     |     |     |     |     |     |     |     |
| --- | --- | --- | -------- | -------- | --- | --- | --- | --- | --- | --- | --- | --- |
L=− 1 T ˜ + n a m e l y g en es ( G ) , d i se a s e s (D ) ,c h e m i ca l s (C ) a n d sp e ci e s ( S ). W e
|     |     | T   | r C B | C V |     |     |     |     |     |     |     |     |
| --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
m (cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32) (cid:32)(cid:32) U (cid:32) (cid:32)(cid:32) (cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32) ge n e r a te o ur bi p a r t it e n e t w o rk s o n e b y o n e b y k e ep in g e v e r y t wo
|     |     | (cid:124) | (cid:123)(cid:122) | (cid:125) |     |     |     |     |     |     |     |     |
| --- | --- | --------- | ------------------ | --------- | --- | --- | --- | --- | --- | --- | --- | --- |
typesofnodesfromthefourandtheconnectionsbetweendifferent
BipartiteModularity
(cid:13) (cid:13) t y p e s . T h i s p r o c e d u r e r e s u l t s i n a l to g e t h e r 6 b i p a r t it e n e t w o r k s .
|     |     | √ (cid:13)          | (cid:13)              | √ (cid:13)          | (cid:13)       | (10) |     |     |     |     |     |     |
| --- | --- | ------------------- | --------------------- | ------------------- | -------------- | ---- | --- | --- | --- | --- | --- | --- |
|     |     | K (cid:13) (cid:88) | (cid:13)              | K (cid:13) (cid:88) | (cid:13)       |      |     |     |     |     |     |     |
|     |     | (cid:13) (cid:13)   | C U (cid:13) (cid:13) | + (cid:13) C        | V (cid:13) − 2 |      |     |     |     |     |     |     |
(cid:13) i · (cid:13) (cid:13) j · (cid:13) 5 . 1 .2 L a b e l e d D a t a s e t s . W e f o ll o w p re v i o u s s t u d y [ 1 9 ] a n d u s e 3
|     |     | N (cid:13) | (cid:13) | M (cid:13) | (cid:13) |     |     |     |     |     |     |     |
| --- | --- | ---------- | -------- | ---------- | -------- | --- | --- | --- | --- | --- | --- | --- |
(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32) i (cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32) (cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)F(cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32) (cid:32) (cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:13) (cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32) j (cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32) (cid:32)(cid:32) (cid:13) (cid:32)(cid:32)(cid:32)F(cid:32)(cid:32)(cid:32)(cid:32)(cid:32)(cid:32) (cid:32)(cid:32)(cid:32)(cid:32) p u b l ic - a v a il a b l e c i t a t i o n n e t w o r k s t o g e n e r a t e o u r l a b e le d b i p ar -
|     |     | (cid:124) |     | (cid:123)(cid:122) | (cid:125) |     |     |     |     |     |     |     |
| --- | --- | --------- | --- | ------------------ | --------- | --- | --- | --- | --- | --- | --- | --- |
titenetworks.ThefirstdatasetisCiteseer[35].Itcontains3,312
CollapsedRegularization
scientificpapersasnodeswith6classlabels,and4,732citations
Thisdefinitionoflossfunctionhasseveralmerits.1)Itisop- as edges among these papers. The second dataset is Cora [35].
timized with respect toCU andCV simultaneously to obtain a Thisdatasetcontains2,708machinelearningpaperswith7labels,
co-partitioninbothpartsofnetworks.2)TheFrobeniusnorms and5,429citations.Usingtextprocessingtechniques,eachnodein
penalizeunbalancedassignmentsandthereforeavoidtrivialas- thesetwodatasetisassociatedwithabinaryfeaturevectorindicat-
signmentsobtainedbyonlyoptimizingthemodularityterm.3) ingwhetherthecurrentwordispresentornotfromavocabulary,
2715

CIKM’22,October17–21,2022,Atlanta,GA,USA CangqiZhouetal.
whosedimensionis1,433forCoraand3,703forCiteseer.Since • Bi-Clustering[24].Itisalsoaspectralco-clusteringmethod.
these two datasets are uni-partite, we follow He et al. [19] and ThedifferencetoCo-Clusteringisthatitassumesanunder-
transformthemtobipartitenetworks,bysplittingthenodesetinto lyingcheckerboardpatternbetweentwotypesofdata.And
two(almost)equal-sizedpartsatfirst,andthenkeepingonlythe itallowsdifferentclusternumbersfordifferentparts.
edgesbetweendifferentparts.Allotheredgesareremoved.Node • LabelPropagation[33].LPalgorithmiterativelyupdates
featuresandlabelsareremained.Thosenodeswithoutinter-part thelabelofeachnodeaccordingtothelabeldistributionin
edgesareremoved.ThethirdcitationdatasetPubMed(withlabels) itsneighborhood.Itwillbedirectlyperformedonbipartite
isdirectlyadoptedfromHeetal.[19].Itisalsoacitationnetwork networks.
with3labels. • MAGNN[12].MAGNNisametapath-basedheterogeneous
embeddingmethodthatisabletoencapsulatesnodefeatures
5.1.3 Large-scaleDatasets. Toevaluatethescalabilityofthepro- intorepresentationlearning.Asbipartitenetworksareof
posedmethod,weadopttheDBLPdatasetofresearchpapersestab- heterogeneity,wedirectlyperformMAGNNonourdatasets.
lishedbyYangetal.[44].Theoriginaldatasetisaheterogeneous • SpectralNet[36].Toincreasethescalabilityandgeneral-
networkwiththreetypesofnodes,includingauthor,venueand izabilityofspectralclustering,thismethodfulfillsthetask
phrases.Eachnodeisassociatedwitha300-dimensionfeaturevec- underadeeplearningframework.
torusingword2vec[28].Wegeneratetwobipartitenetworksusing • DMoN[38].Bydevelopinganeffectivegraphpoolingstrat-
authorandphrasenodesbasedondifferentauthorrelationships, egyingraphneuralnetworks,DMoNisabletoclustergraph
co-authorshiporcitation. nodesbasedonmodularitymeasureinanend-to-endway.
Inaddition,tofurthervalidateourmethod,weconductexperi-
mentsonadatasetwithanorderofmagnitudemoreedgesthan Amongallthesecomparisonmethods,onlyMAGNN,Spectral-
thosefromDBLP.ThisOGBN-arXivdatasetisacitationnetwork NetandDMoNsupportlearningwithnodeattributes.Wealsoim-
ofallthecomputersciencearXivpapersindexbyMAG[42].Each plementanothertwomethods,BiNE[13]andGAP[30].However,
node,i.e.paper,isassociatedwitha128-dimensionalfeatureby underthesamesettings,BiNEshowsdegradedperformance,and
averagingtheembeddingsofallthetitlewordsandabstractwords. GAPisverytime-consumingunderourexperimentalenvironment.
WestillusethemethodinHeetal.[19]andtransformtheoriginal Sowedonotreporttheresultsofthesetwomethods.
networkintoabipartiteone.
ThestatisticsofdatasetscanbefoundinTable1forunlabeled 5.4 ParameterSettingsandConfigurations
networks,andTable2forlabelednetworks. For all comparison methods, we have diligently tuned their pa-
rameterstoperformourexperiments.Somecommonsettingsare
5.2 EvaluationMetrics detailedasfollows.Forthosedatasetswithground-truthlabels,
Asthemaingoalofthisstudyistogiveoptimizedco-partition thepresetclusternumberparameterissettotheactualnumberof
ofnodesinbipartitenetworksinanend-to-endmanner,first,we labels.Forthedatasetswithoutlabels,wehavetriedoutarangeof
reportthegraph-levelmetric,Barber’smodularityQB ofbipartite valuesandkeeptheoptimal.Thelearningrateofallneuralmethods
networksforalldatasets.Forthosenetworkswithclasslabels,we is1.0e−3.
alsoreportthenormalizedmutualinformation(NMI)betweenpar- TheclassicCo-ClusteringandBi-Clusteringalgorithmsareim-
titionassignmentsandground-truthlabels.Ourmethodisfully plementedusingthescikitpackage.Exceptclusternumber,other
unsupervised.Theground-truthlabelsareonlyusedforevaluation. parametersaresetbydefault.Weadopttheigraphpackageto
NMIandmodularityarebasicallythemostwidely-usedevaluation implementtheLPalgorithm,withparametersbeingthedefault.
metricsforcommunitydetectionwithandwithoutlabels,respec- SomekeyparametersofMAGNN,SpectralNetandDMoNareset
tively[5]. asfollows.ForMAGNN,thedimensionofhiddenstatesis64;the
numberofattentionheadsis8;thenumberofsampledneighborsis
5.3 ComparisonMethods 50;thedimensionoftheattentionvectoris128.ForSpectralNet,its
architectureconsistsof4layersoffeedforwardnetworks,with1024,
Weadoptadiverserangeofcomparisonmethodsforperformance
1024,512and16nodesineachlayer.ForDMoN,thedimensionof
evaluation.Thesemethodsaremainlydividedinto3classes:(1)
inputlayeris1024;thedimensionofGCN’shiddenlayeris128;
classicnon-neuralnetwork-basedgraphclusteringmethods,includ-
anddimensionofGCN’soutputlayeris64.
ingCo-Clustering,Bi-Clustering,andLabelPropagationmethod
ForourmethodwithbothGCN(BiCoN+GCN)andgraphsam-
forcommunitydetection.Thesemethodsdonotleveragenodefea-
pling(BiCoN+SAGE),thedimensionsoftheinputlayer,thehidden
tureinformation.(2)networkembeddingbasedmethodsMAGNN.
layerandtheoutputlayerforeachpartofnodesare1024,128,
Communityassignmentscanbeachievedbyperformingk-means
64,respectively.Forthelattermodel,thenumberofhopsusedfor
algorithmontheproducednodeembeddings.(3)neuralnetwork-
neighborsamplingissetto2.Andthesamplesizeissetto[15,25].
basedclusteringmethods,includingSpectralNetandDMoN.The
AllexperimentsareperformedonaPCwithanIntelCorei7-
detailsaregivenasfollows.
9700kCPU,32GBRAMandaTitan-VGPUwith12GBmemory.
• Co-Clustering[7].Thismethodusesspectraloptimization Underthisenvironment,amongallneuralnetwork-basedmeth-
to solve the relaxed normalized cut problem of bipartite ods,SpectralNet,DMoNandourBiCoN+GCNyieldout-of-memory
networks.Itisarguablytheveryfirstco-clusteringmethod (OOM) exceptions and fail to output results on two large-scale
fortwodifferentdataentities. datasets,sincethesemethodsrequiretoinputthewholenetwork
2716

End-to-endModularity-basedCommunityCo-partitioninBipartiteNetworks CIKM’22,October17–21,2022,Atlanta,GA,USA
Table3:CommunitydetectionresultsintermsofBarber’smodularityQB on6unlabeledbipartitenetworks.Thebestresults
arehighlightedwithboldunderlinednumbers,andthesecondbestresultsarehighlightedbyunderlines.
ModularityQB
Dataset C-D C-G C-S G-D S-D S-G
Co-Clustering 0.0576±0.0032 0.1082±0.0069 0.2640±0.0104 0.0949±0.0046 0.1896±0.0304 0.2939±0.0237
Bi-Clustering 0.0226±0.0057 0.1136±0.0075 0.1808±0.0087 0.0603±0.0007 0.1388±0.0106 0.2278±0.0175
LP 0.0822±0.0028 0.3454±0.0201 0.4730±0.0020 0.2024±0.0944 0.3420±0.0117 0.4701±0.0037
MAGNN 0.1879±0.0110 0.2015±0.0098 0.2413±0.0139 0.2010±0.0101 0.3025±0.0523 0.3011±0.0494
SpectralNet 0.0498±0.0019 0.1151±0.0033 0.4528±0.0030 0.1166±0.0020 0.3394±0.0123 0.3331±0.0452
DMoN 0.1739±0.0070 0.1965±0.0071 0.3739±0.0120 0.2268±0.0098 0.4135±0.0281 0.4658±0.0167
BiCoN+GCN 0.2697±0.0042 0.3620±0.0016 0.5370±0.0017 0.3023±0.0123 0.3722±0.0063 0.4676±0.0047
BiCoN+SAGE 0.2466±0.0045 0.3254±0.0086 0.4889±0.0065 0.2854±0.0102 0.3675±0.0136 0.5246±0.0084
Table4:CommunitydetectionresultsintermsofmodularityQBandNMIon3labeledbipartitenetworks.Thebestresultsare
highlightedwithboldunderlinednumbers,andthesecondbestresultsarehighlightedbyunderlines.Thecirclednumbers
indicatetherankingofNMIscores.
Citeseer Cora PubMed
QB NMI QB NMI QB NMI
Co-Clustering 0.7174±0.0102 0.0487±0.0042 0.6518±0.0067 0.3175±0.0045 0.6416±0.0088 2 0.2181±0.0041
Bi-Clustering 0.6515±0.0114 0.0450±0.0052 0.5945±0.0200 0.2650±0.0379 0.3033±0.0361 0.1580±0.0564
LP 0.8392±0.0024 1 0.1698±0.0011 0.8173±0.0024 0.2384±0.0106 0.8033±0.0016 0.0360±0.0005
MAGNN 0.4371±0.0484 2 0.1606±0.0177 0.3378±0.0493 0.2121±0.0073 0.5187±0.0142 0.1477±0.0218
SpectralNet 0.8617±0.0124 0.0483±0.0046 0.8216±0.0027 0.3189±0.0079 0.6537±0.0029 1 0.2564±0.0049
DMoN 0.8696±0.0021 0.0880±0.0108 0.8189±0.0070 1 0.4053±0.0109 0.6696±0.0060 3 0.2146±0.0154
BiCoN+GCN 0.8921±0.0101 3 0.1150±0.0144 0.8301±0.0042 2 0.3546±0.0135 0.8150±0.0047 4 0.1893±0.0085
BiCoN+SAGE 0.8313±0.0067 0.0091±0.0009 0.7515±0.0163 0.0541±0.0100 0.6810±0.0365 0.0005±0.0001
withoutsamplinginasinglebatch.AsMAGNNadoptsmetapath- 5.6 ResultsonLabeledDatasets
basedsamplingapproach,andourBiCoN+SAGEadoptsneighbor Theresultson3labeleddatasetsareshowninTable4.Boththemean
samplingapproach,thesetwomethodscanbesuccessfullyaccom- anddeviationvaluesofmodularityandNMIarereported.NMIis
plishedonalldatasets.Therefore,ontheunlabeledandlabeled evaluatedbycomparingtherevealedcommunityassignmentsto
datasets,theresultsofallmethodsarereported.Onthelarge-scale theground-truthassignmentsindicatedbynodelabels.Foreach
datasets,onlytheresultsofMAGNNandBiCoN+SAGEarereported. experiment,weranktheNMIscoresandmarkwithcirclednumbers.
Eachsingleexperimentwillbeperformed5timesindependently. Fromthetable,wehavethefollowingobservations:
Werecordthemeanvaluesandthestandarddeviationsoftheeval-
uationmetrics.
• BiCoN+GCNachieveshighvaluesofmodularity,andranks
firstonall3labeleddatasetsintermsofbipartitemodularity,
5.5 ResultsonUnlabeledDatasets
whichindicatesthattherevealedmodularstructureonthese
Theresultingmodularityvaluesperformedon6unlabeleddatasets datasetsisremarkablyinformative.
areshowninTable3,wherethetop-1andtop-2modularityvalues • TheclassicLPmethodexhibitscompetitiveperformance.
arehighlighted.Fromthetable,weobservethat: Andtheneuralnetwork-basedSpectralNetandDMoNper-
• Ourmethodachieves5bestand4secondbestresultsoutof formwellonCiteseerandCora.
6comparisons. • Almost all methods show degraded performance on the
• LP and DMoN show relatively strong and robust perfor- PubMeddataset,exceptourmethodandLP.Anditismore
mancecomparedtoothercomparisonmethods.However, obviousforSpectralNetandDMoN.Theprobablereasonis
sometimesLPmaysufferfrominstabilityissues[14]. thatboththenodesetandedgesetofPubMedisanorderof
• Sampling-basedBiCoN+SAGEdoescompromiseperformance, magnitudelargercomparedtoCiteseerandCora.
butthegaptoGCN-basedmethodisnotlarge(around8%). • TheresultingNMIvaluesonCiteseerandPubMedarerel-
• OurproposedBiCoN+GCNmethodshowsreasonablelow atively low. The reason might be that simultaneously as-
variances. signingtwotypesofnodesintoacommonsetofclusters
2717

CIKM’22,October17–21,2022,Atlanta,GA,USA CangqiZhouetal.
reesetiC
aroC
deMbuP
Figure2:VisualizationofthetrainingprocessesofBiCoN+GCNonthreelabeleddatasets.Astrainingepochincreases,clusters
boundariesbecomeclearer,andmodularityvaluesincreasecontinuously.
Table5:Communitydetectionresultsonlargenetworks. andourBiCoN+SAGEcouldaccomplishthetasks.Theresultsare
showninTable5.
ModularityQB WereporttheresultsofBiCoN+SAGEandMAGNNwithtwo
batchsizes,2000and9000.Thelargerthebatchsizeis,thecloser
Dataset Citation Co-author OGBN-arXiv
thematchbetweenthesampledgraphandthewholegraphis.From
MAGNN(2k) 0.3199±0.0333 0.1456±0.0259 0.4116±0.0013 thistable,wefindthat:
MAGNN(9k) 0.3214±0.0027 0.1662±0.0033 0.4357±0.0048
• Onallthreedatasets,BiCoN+SAGEoutperformsMAGNN
BiCoN+SAGE(2k) 0.3204±0.0530 0.2114±0.0806 0.4556±0.0004
significantly.EventheresultsofBiCoNusingsmallbatch
BiCoN+SAGE(9k) 0.3831±0.0503 0.3055±0.0372 0.4636±0.0021
size(2000)can(almost)outperformtheresultsofMAGNN
usinglargebatchsize.
• AspointedoutbyFortunatoandBarthelemy[11],thata
bringsdifficultiestoalgorithmstomatchthelabels.OurBi-
value of modularity larger than 0.3–0.4 is a clear indica-
CoN+GCNranks2nd,3rdand4thoutof8methodsonthese
tionofmodularstructure,byusingsamplingmethod,our
datasets.ItachievesmoderateperformanceintermsofNMI.
partitionresultsonthesethreedatasetsrevealsreasonable
communitiesonbipartitenetworks.
5.7 ResultsonLarge-scaleDatasets
• Asthebatchsizeincreases,QB becomeslarger,andthesu-
Hereweevaluatethescalabilityoftheproposedmethodonrel- periorityofourmethodbecomesmoresignificant.
ativelylargedatasets.CoauthorandCitationarealmost4times
Theaboveresultsandanalysisdemonstratetheefficacyofthe
largerinthesizeofnodeset,and2timeslargerinthesizeofedge
proposedBiCoNframeworkforend-to-endcommunitydetection
set,thanthelargestdatasetusedinpreviousexperiments.And
inbipartitenetworks.
OGBN-arXivismorethan10timeslargerinthesizeofedgeset.
Forsomeneuralnetwork-basedmethods,includingSpectralNet,
5.8 Visualization
DMoNandourBiCoN+GCN,itisinfeasibletoinputthewhole
adjacencymatricesofthesetwonetworksunderourexperimental Wealsovisualizethenoderepresentationslearnedbyourmethod
environment.Onlytwosampling-basedneuralmethods,MAGNN (BiCoN+GCN)usingt-SNE[40].Inordertoclearlyshowtheresults,
2718

End-to-endModularity-basedCommunityCo-partitioninBipartiteNetworks CIKM’22,October17–21,2022,Atlanta,GA,USA
0.90
0.85
0.80
0.75
Citeseer Cora PubMed
ytiraludom
s'rebraB
Table6:Theeffectofregularizers
GCN Layers
1−layer Regularizer ModularityQB
2−layer HardRegularizer 0.7985±0.0023
3−layer
SoftRegularizer 0.7415±0.0481
Off-DiagonalRegularizer 0.7736±0.0038
Collapsed(usedinthispaper) 0.8301±0.0042
the highest scores. And when the number of layers gets larger,
modularitydramaticallydecreases.Thisphenomenonisconsistent
withtheresultfoundbyHamiltonetal.[18].Thereasonisprobably
thatstackingtoomanylayersleadstooverfitting.
5.10 EffectofRegularizers
Figure3:Sensitivityofmodularityvalueswithrespecttothe Atlast,weexaminetheeffectonperformancebroughtbydifferent
numberofGCNlayers. regularizationmethods.Wecomparethecollapsedregularizerused
inourmethod,with3otherregularizationmethods:
• HardOrthogonalRegularization[38]:ItusesQRdecom-
weselectthethreemedium-sizeddatasetswithlabels,Citeseer,Cora positionviaCholeskyalgorithmtoorthogonalizetheassign-
andPubMed,forvisualization.Thechangesofthedistributionsof mentmatrices.
datarepresentationsandmodularityvalueswiththeincreaseof • SoftOrthogonalRegularization∥CTC−I∥ F [3]:Itisused
trainingepochsareshowninFigure2.Weobservethat: intheMinCutpoolingmethodthatleveragesgraphneural
• Asthetrainingprocessprogresses,inalldatasets,thebound- networkstooptimizealossrelatedtonormalizedminimum
cutproblem.
ary of each cluster becomes clearer, and the modularity
• Off-DiagonalOrthogonalRegularizationβ∥CTC⊙(1−
increasescontinuously.Whenthetrainingepochnumber
I)∥[4]:Itisamodifiedformofsoftorthogonalregularization
reachestoabout40–50,thesedistributionsexhibitobvious
originallyusedinBigGAN.1isamatrixwithallelementsset
clusteringtendencies.
• Sincealldatasetsarebipartite,theclustersareactuallyco- to1.Sothediagonaltermsareremovedfromthisregularizer.
Duringimplementation,β issetto10−4.
partitionsoftwotypesofnodes.Nevertheless,theclustering
resultsareconsistentwithground-truthlabels.Wecanob- TheresultsondatasetCorawithdifferentregularizationsare
serveclearcommunitystructurecorrespondingto6,7and3 reportedinTable6.Weobservethatthecollapsedregularization
groundtruthlabelsforeachdataset,respectively. achievesthehighestmeanvaluesofmodularity.
• Furthermore,everypairofclustersarelinearlyseparable TheabovesensitivityresultsofthenumberofGCNlayersand
fordatasetsCiteseerandCora.Andtheboundariesbetween regularizationmethodsdemonstratetherationaleoftheproposed
clustersinPubMedarecleartoo.Thereareseldomanyover- framework.
lappingareas.
6 CONCLUSION
Intuitively,theaboveobservationsdemonstratethattherepresenta-
tionslearnedbyourmethodaremeaningful,andtheyarebeneficial Inthispaper,weproposeBiCoN,anend-to-endlearningframework
totheend-to-endclusteringtasks. forcommunityco-partitioninbipartitenetworks.Inviewofthe
challengeofend-to-enddeepcommunitydetectioninnetworks
5.9 SensitivityAnalysis withheterogeneity,weextendthewidely-usedspectralandspatial
graphconvolutionoperatorstobipartitescenariosfornodefeature
ToinvestigatethevariationinperformanceofBiCoNwithrespec-
encoding.Thenweformulateanovelmodularity-basedlossfunc-
tivetosomekeyhyper-parameters,weconductseveralsensitivity
tionwithcollapsedregularizationsontwoassignmentmatrices.
analysis.
End-to-endunsupervisedcommunitydetectioncanbeachievedby
First,weaddamultipliertothecollapsedregularizationtermin
optimizingthelossfunctionwithrespecttonetworkweights.Com-
thelossfunctionEq.(10)toinvestigatetheeffectbetweenthetwo
prehensiveexperimentsonvarioustypesofdatasetsdemonstrate
termsinthelossfunction.Themultipliertakesarangeofvalues
theefficacyoftheproposedmethod.
in{0.5,0.6,0.7,0.8,0.9}.However,wedonotobservesignificant
variationsinperformanceforbothBiCoN+GCNandBiCoN+SAGE,
ACKNOWLEDGMENTS
whichshowsrobustnessoftheproposedlossfunctionforlearning.
ThisworkwassupportedbytheNationalKeyResearchandDevel-
Second,wevarythenumberoflayersinbothGCNandSAGE.
opmentProgramofChina(No.2018AAA0102002),theNationalNat-
AsshowninFigure3(a),a2-layerGCNfeatureencodingnetwork
uralScienceFoundationofChina(No.61902186and62076130),and
achievesthehighestmodularityscores.WithSAGE,thesituation
theOpenResearchProjectsofZhejiangLab(No.2019KD0AD01/015).
is similar, i.e., a 2-layered neighbor sampling network achieves
2719

CIKM’22,October17–21,2022,Atlanta,GA,USA CangqiZhouetal.
REFERENCES
(2014),012805.
[1] EmmanuelAbbe.2017.Communitydetectionandstochasticblockmodels:Recent [26] AnnaCFLewis,NickSJones,MasonAPorter,andCharlotteMDeane.2010.The
developments.TheJournalofMachineLearningResearch18,1(2017),6446–6531. functionofcommunitiesinproteininteractionnetworksatmultiplescales.BMC
[2] MichaelJBarber.2007.Modularityandcommunitydetectioninbipartitenet- SystemsBiology4,1(2010),1–14.
[27] YeLi,ChaofengSha,XinHuang,andYanchunZhang.2018.Communitydetection
works.PhysicalReviewE76,6(2007),066102.
inattributedgraphs:Anembeddingapproach.InThirty-secondAAAIConference
[3] FilippoMariaBianchi,DanieleGrattarola,andCesareAlippi.2020.Spectralclus-
onArtificialIntelligence,Vol.32.338–345.
teringwithgraphneuralnetworksforgraphpooling.InInternationalConference
[28] TomasMikolov,IlyaSutskever,KaiChen,GregSCorrado,andJeffDean.2013.
onMachineLearning.PMLR,874–883.
Distributedrepresentationsofwordsandphrasesandtheircompositionality.In
[4] AndrewBrock,JeffDonahue,andKarenSimonyan.2018. LargescaleGAN
AdvancesinNeuralInformationProcessingSystems.3111–3119.
trainingforhighfidelitynaturalimagesynthesis.arXivpreprintarXiv:1809.11096
[29] MarijaMitrovićandBosiljkaTadić.2012.Dynamicsofbloggers’communities:
(2018).
Bipartitenetworksfromempiricaldataandagent-basedmodeling.PhysicaA:
[5] TanmoyChakraborty,AyushiDalmia,AnimeshMukherjee,andNiloyGanguly.
StatisticalMechanicsanditsApplications391,21(2012),5264–5278.
2017.Metricsforcommunityanalysis:Asurvey.ACMComputingSurveys(CSUR)
[30] AzadeNazi,WillHang,AnnaGoldie,SujithRavi,andAzaliaMirhoseini.2019.
50,4(2017),1–37.
GAP:Generalizableapproximategraphpartitioningframework.arXivpreprint
[6] ZhengdaoChen,LishaLi,andJoanBruna.2018.Supervisedcommunitydetec-
arXiv:1903.00614(2019).
tionwithlinegraphneuralnetworks.InInternationalConferenceonLearning
[31] MarkEJNewman.2006. Modularityandcommunitystructureinnetworks.
Representations.
ProceedingsoftheNationalAcademyofSciences103,23(2006),8577–8582.
[7] InderjitSDhillon.2001. Co-clusteringdocumentsandwordsusingbipartite
[32] PaolaPesántez-CabreraandAnanthKalyanaraman.2017. Efficientdetection
spectralgraphpartitioning.InProceedingsofthe7thACMSIGKDDInternational
ofcommunitiesinbiologicalbipartitenetworks. IEEE/ACMTransactionson
ConferenceonKnowledgeDiscoveryandDataMining.269–274.
ComputationalBiologyandBioinformatics16,1(2017),258–271.
[8] YuxiaoDong,ZiniuHu,KuansanWang,YizhouSun,andJieTang.2020.Het-
[33] UshaNandiniRaghavan,RékaAlbert,andSoundarKumara.2007.Nearlinear
erogeneousnetworkrepresentationlearning.InProceedingsoftheTwenty-Ninth
timealgorithmtodetectcommunitystructuresinlarge-scalenetworks.Physical
InternationalConferenceonInternationalJointConferencesonArtificialIntelligence,
ReviewE76,3(2007),036106.
Vol.20.4861–4867.
[34] MartinRosvallandCarlTBergstrom.2008.Mapsofrandomwalksoncomplex
[9] MartinGEverettandStephenPBorgatti.2013.Thedual-projectionapproach
networksrevealcommunitystructure.ProceedingsoftheNationalAcademyof
fortwo-modenetworks.SocialNetworks35,2(2013),204–210.
Sciences105,4(2008),1118–1123.
[10] SantoFortunato.2010.Communitydetectioningraphs.PhysicsReports486,3-5
[35] PrithvirajSen,GalileoNamata,MustafaBilgic,LiseGetoor,BrianGalligher,and
(2010),75–174.
TinaEliassi-Rad.2008.Collectiveclassificationinnetworkdata.AIMagazine29,
[11] SantoFortunatoandMarcBarthelemy.2007. Resolutionlimitincommunity
3(2008),93–93.
detection.ProceedingsoftheNationalAcademyofSciences104,1(2007),36–41.
[36] UriShaham,KellyStanton,HenryLi,BoazNadler,RonenBasri,andYuvalKluger.
[12] XinyuFu,JianiZhang,ZiqiaoMeng,andIrwinKing.2020. MAGNN:Metap-
2018.SpectralNet:Spectralclusteringusingdeepneuralnetworks.arXivpreprint
athaggregatedgraphneuralnetworkforheterogeneousgraphembedding.In
arXiv:1801.01587(2018).
ProceedingsofTheWebConference2020.2331–2341.
[37] XingSu,ShanXue,FanzhenLiu,JiaWu,JianYang,ChuanZhou,WenbinHu,Ce-
[13] MingGao,LeihuiChen,XiangnanHe,andAoyingZhou.2018.BiNE:Bipartite
cileParis,SuryaNepal,DiJin,etal.2021.Acomprehensivesurveyoncommunity
networkembedding.InThe41stInternationalACMSIGIRConferenceonResearch
detectionwithdeeplearning.arXivpreprintarXiv:2105.12584(2021).
&DevelopmentinInformationRetrieval.715–724.
[38] AntonTsitsulin,JohnPalowitch,BryanPerozzi,andEmmanuelMüller.2020.
[14] SaraEGarzaandSatuElisaSchaeffer.2019. Communitydetectionwiththe
Graphclusteringwithgraphneuralnetworks.arXivpreprintarXiv:2006.16904
labelpropagationalgorithm:Asurvey.PhysicaA:StatisticalMechanicsandits
(2020).
Applications534(2019),122058.
[39] ShoTsugawa.2019. Empiricalanalysisoftherelationbetweencommunity
[15] JustinGilmer,SamuelSSchoenholz,PatrickFRiley,OriolVinyals,andGeorgeE
structureandcascadingretweetdiffusion.InProceedingsoftheInternational
Dahl.2017. Neuralmessagepassingforquantumchemistry.InInternational
AAAIConferenceonWebandSocialMedia,Vol.33.493–504.
ConferenceonMachineLearning.PMLR,1263–1272.
[40] LaurensVanderMaatenandGeoffreyHinton.2008.Visualizingdatausingt-SNE.
[16] MichelleGirvanandMarkEJNewman.2002. Communitystructureinsocial
JournalofMachineLearningResearch9,11(2008).
andbiologicalnetworks.ProceedingsoftheNationalAcademyofSciences99,12
[41] PetarVeličković,GuillemCucurull,ArantxaCasanova,AdrianaRomero,Pietro
(2002),7821–7826.
Liò,andYoshuaBengio.2018.Graphattentionnetworks.InInternationalConfer-
[17] RogerGuimera,MartaSales-Pardo,andLuísANunesAmaral.2007. Module
enceonLearningRepresentations.
identificationinbipartiteanddirectednetworks.PhysicalReviewE76,3(2007),
[42] KuansanWang,ZhihongShen,ChiyuanHuang,Chieh-HanWu,YuxiaoDong,
036102.
andAnshulKanakia.2020. Microsoftacademicgraph:Whenexpertsarenot
[18] WilliamLHamilton,RexYing,andJureLeskovec.2017.Inductiverepresentation
enough.QuantitativeScienceStudies1,1(2020),396–413.
learningonlargegraphs.InProceedingsofthe31stInternationalConferenceon
[43] XiaoWang,HouyeJi,ChuanShi,BaiWang,YanfangYe,PengCui,andPhilipSYu.
NeuralInformationProcessingSystems.1025–1035.
2019.Heterogeneousgraphattentionnetwork.InTheWorldWideWebConference.
[19] ChaoyangHe,TianXie,YuRong,WenbingHuang,JunzhouHuang,XiangRen,
2022–2032.
andCyrusShahabi.2019.Cascade-BGNN:Towardefficientself-supervisedrepre-
[44] CarlYang,YuxinXiao,YuZhang,YizhouSun,andJiaweiHan.2020.Heteroge-
sentationlearningonlarge-scalebipartitegraphs.arXivpreprintarXiv:1906.11994
neousnetworkrepresentationlearning:Aunifiedframeworkwithsurveyand
(2019).
benchmark.IEEETransactionsonKnowledgeandDataEngineering(2020).
[20] YutingJia,QinqinZhang,WeinanZhang,andXinbingWang.2019.Community-
[45] LiangYang,XiaochunCao,DongxiaoHe,ChuanWang,XiaoWang,andWeix-
GAN:Communitydetectionwithgenerativeadversarialnets.InTheWorldWide
iongZhang.2016.Modularitybasedcommunitydetectionwithdeeplearning.
WebConference.784–794.
InProceedingsoftheTwenty-FifthInternationalJointConferenceonArtificial
[21] DiJin,ZiyangLiu,WeihaoLi,DongxiaoHe,andWeixiongZhang.2019.Graph
Intelligence.2252–2258.
convolutionalnetworksmeetmarkovrandomfields:Semi-supervisedcommunity
[46] ChuxuZhang,DongjinSong,ChaoHuang,AnanthramSwami,andNiteshV
detectioninattributenetworks.InProceedingsoftheAAAIConferenceonArtificial
Chawla.2019.Heterogeneousgraphneuralnetwork.InProceedingsofthe25th
Intelligence,Vol.33.152–159.
ACMSIGKDDInternationalConferenceonKnowledgeDiscovery&DataMining.
[22] DiJin,ZhizhiYu,PengfeiJiao,ShiruiPan,PhilipSYu,andWeixiongZhang.2021.
793–803.
Asurveyofcommunitydetectionapproaches:Fromstatisticalmodelingtodeep
[47] TianqiZhang,YunXiong,JiaweiZhang,YaoZhang,YizhuJiao,andYangyong
learning.arXivpreprintarXiv:2101.01669(2021).
Zhu.2020.CommDGI:Communitydetectionorienteddeepgraphinfomax.In
[23] ThomasNKipfandMaxWelling.2016.Semi-supervisedclassificationwithgraph
Proceedingsofthe29thACMInternationalConferenceonInformation&Knowledge
convolutionalnetworks.arXivpreprintarXiv:1609.02907(2016).
Management.1843–1852.
[24] YuvalKluger,RonenBasri,JosephTChang,andMarkGerstein.2003.Spectral
[48] ZhihuaZhu,XinxinFan,XiaokaiChu,andJingpingBi.2020.HGCN:Aheteroge-
biclusteringofmicroarraydata:Coclusteringgenesandconditions. Genome
neousgraphconvolutionalnetwork-baseddeeplearningmodeltowardcollective
Research13,4(2003),703–716.
classification.InProceedingsofthe26thACMSIGKDDInternationalConference
[25] DanielBLarremore,AaronClauset,andAbigailZJacobs.2014. Efficiently
onKnowledgeDiscovery&DataMining.1161–1171.
inferringcommunitystructureinbipartitenetworks. PhysicalReviewE90,1
2720