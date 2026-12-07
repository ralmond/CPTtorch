\name{EStepScore}
\alias{EStepScore}
\alias{expMatProf}
\alias{expMatEvid}
\title{Score Students and Calculate Expected Tables}
\description{

  \code{EStepScore} does the E-step of the EM algorithm.  It calls
  \code{\link{scoreOne}} to score and then \code{expMatProf} to build the
  proficiency tables and \code{expMatEvid} to build the evidence tables.
  The tables are added to Redis, and the CPTs for scoring are taken from
  Redis as well.

}
\usage{
EStepScore(isubj, data = DATA, omega = OMEGA, qq = QQ, tred = TRED)
expMatProf(sm, omega=OMEGA, tred=TRED)
expMatEvid(sm, isubj, data = DATA, qq = QQ, tred = TRED)
}
\arguments{
  \item{isubj}{Which subject is being processed.}
  \item{sm}{The tensor with the student model, the output of
    \code{\link{scoreOne}}.}
  \item{data}{A matrix with rows corresponding to subjects, and columns
    corresponding to tasks.}
  \item{omega}{A logical matrix giving the parents for each factor
    of the proficiency model.  Rows correspond to factors and columns to
    proficiencies.}
  \item{qq}{A logical matrix giving the parent variables for evidence models.
    The rows correspond to tasks and columns to proficiencies.}
  \item{tred}{A \code{\link{tred}} object linking to the Redis instance.}
}
\details{

  These functions are designed to work on clusters running on different
  threads and communicating via Redis.  It assumes that the proficiency
  model and the evidence models are stored in Redis and are used by
  the \code{\link{scoreOne}} function, which is the first step of
  \code{EStepScore}.

  The function \code{expMatEvid} calculates a contribution to the expected
  contingency table of the proficiency variables and the outcome variable for
  each evidence model.  This expected matrix is the sum over the expected matrix
  for all subjects.  The calculated matrix is added to a sum which is kept
  in Redis.

  The function \code{expMatProf} works in a similar manner with the factors
  of the proficiency model.

}
\value{
  These functions do not have a particular return value, they are called
  for their side effects (adding to the expected tables in Redis).
}
\author{Russell Almond}
\note{

  The tensors are added to Redis using the \code{\link{tred}$PLUSt} method.
  The field in Redis is a list.  The \code{$PLUSt} method pops the rightmost
  value from the list, if it is a tensor, it is added to the current value and
  the sum is pushed onto the list.  If the popped value is null, the table
  is just pressed onto the list.  In the race condition where a second thread
  tries to add a table between the pop and the push for another thread, then
  two elements will be pushed onto the list.  The \code{\link{Mstep}} functions
  add all the values on the list.  The sum is communative and associative, so
  this should result in a correct sum.

}
\seealso{
  \code{\link{scoreOne}}, \code{\link{tred}}, \code{\link{Mstep}},
  \code{\link{EMloop}}
}
\examples{
##---- Should be DIRECTLY executable !! ----
##-- ==>  Define data, use random,
##--	or standard data sets, see data().

## The function is currently defined as
function (isubj, data = DATA, omega = OMEGA, qq = QQ, tred = TRED)
{
    tryCatch({
        sm <- scoreOne(isubj, data, tred)
        expMatProf(sm, omega, tred)
        expMatEvid(sm, isubj, data, qq, tred)
    }, error = function(e) list("Estep Error", conditionMessage(e),
        conditionCall(e)))
  }
}
% Add one or more standard keywords, see file 'KEYWORDS' in the
% R documentation directory (show via RShowDoc("KEYWORDS")):
% \keyword{ ~kwd1 }
% \keyword{ ~kwd2 }
% Use only one keyword per line.
% For non-standard keywords, use \concept instead of \keyword:
% \concept{ ~cpt1 }
% \concept{ ~cpt2 }
% Use only one concept per line.
